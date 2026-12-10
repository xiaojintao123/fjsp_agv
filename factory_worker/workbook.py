"""Read the factory's six-sheet XLSX using the standard library, without editing it.

Only the SUM/MAX-range formulas actually used in the supplied template are
supported. They are recalculated from source cells; formula caches are audited.
Unrecognised formulas fail rather than silently using a potentially stale cache.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
import json
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
RNS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REQUIRED = ("01任务表", "02工序需求表", "03物料表", "04设备表", "05班组库", "06参数与约束表")


class WorkbookError(ValueError):
    pass


def col_number(label):
    n = 0
    for c in label:
        n = n * 26 + ord(c) - 64
    return n


def col_label(n):
    text = ""
    while n:
        n, rem = divmod(n - 1, 26)
        text = chr(65 + rem) + text
    return text


class SourceWorkbook:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.sha256 = sha256(self.path.read_bytes()).hexdigest()
        self.cells, self.formulas, self.cache_differences = {}, {}, []
        self.evaluated_formulas=set()
        self._active = set()
        with zipfile.ZipFile(self.path) as z:
            book = ET.fromstring(z.read("xl/workbook.xml"))
            prop = book.find("m:workbookPr", NS)
            self.date1904 = prop is not None and prop.get("date1904") in ("1", "true")
            rel = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
            targets = {r.get("Id"): r.get("Target") for r in rel}
            strings = []
            if "xl/sharedStrings.xml" in z.namelist():
                for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
                    strings.append("".join(t.text or "" for t in si.iterfind(".//m:t", NS)))
            for sheet in book.findall("m:sheets/m:sheet", NS):
                name = sheet.get("name")
                target = targets[sheet.get("{" + RNS + "}id")]
                target = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
                values, formulas = {}, {}
                for c in ET.fromstring(z.read(target)).findall(".//m:sheetData/m:row/m:c", NS):
                    address = c.get("r")
                    value_node, f = c.find("m:v", NS), c.find("m:f", NS)
                    raw = value_node.text if value_node is not None else None
                    typ = c.get("t")
                    if typ == "s":
                        value = strings[int(raw)] if raw is not None else None
                    elif typ == "inlineStr":
                        value = "".join(t.text or "" for t in c.iterfind(".//m:t", NS))
                    elif typ == "b":
                        value = raw == "1"
                    elif typ == "e":
                        raise WorkbookError(f"Excel error at {name}!{address}: {raw}")
                    elif typ in ("str", "d"):
                        value = raw
                    else:
                        value = float(raw) if raw is not None else None
                        if isinstance(value, float) and value.is_integer():
                            value = int(value)
                    values[address] = value
                    if f is not None:
                        if not f.text:
                            raise WorkbookError(f"Unsupported shared/empty formula at {name}!{address}")
                        formulas[address] = f.text
                self.cells[name], self.formulas[name] = values, formulas

    def value(self, sheet, address):
        address = address.replace("$", "")
        key = (sheet, address)
        if address not in self.formulas[sheet]:
            return self.cells[sheet].get(address)
        if key in self._active:
            raise WorkbookError(f"Circular formula: {sheet}!{address}")
        self._active.add(key)
        try:
            formula = self.formulas[sheet][address]
            match = re.fullmatch(r"(SUM|MAX)\('([^']+)'!\$?([A-Z]+)\$?(\d+):\$?([A-Z]+)\$?(\d+)\)(?:\*([0-9.]+))?", formula)
            if not match:
                raise WorkbookError(f"Unsupported formula at {sheet}!{address}: {formula}")
            fn, source, ca, ra, cb, rb, factor = match.groups()
            values = [self.value(source, f"{col_label(c)}{r}")
                      for r in range(int(ra), int(rb) + 1)
                      for c in range(col_number(ca), col_number(cb) + 1)]
            numeric = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
            value = (sum(numeric) if fn == "SUM" else max(numeric)) * (float(factor) if factor else 1)
            self.evaluated_formulas.add(key)
            cached = self.cells[sheet].get(address)
            if cached is None or abs(float(cached) - value) > 1e-7:
                self.cache_differences.append({"sheet": sheet, "cell": address, "cached": cached, "recomputed": value})
            return value
        finally:
            self._active.remove(key)

    def rows(self, sheet, max_columns=None):
        nr = max((int(re.search(r"\d+", a).group()) for a in self.cells[sheet]), default=0)
        nc = max((col_number(re.match(r"[A-Z]+", a).group()) for a in self.cells[sheet]), default=0)
        if max_columns is not None:nc=min(nc,max_columns)
        return [[self.value(sheet, f"{col_label(c)}{r}") for c in range(1, nc + 1)] for r in range(1, nr + 1)]

    def date(self, value):
        if value in (None, ""):
            return None
        if isinstance(value, (int, float)):
            origin = datetime(1904, 1, 1) if self.date1904 else datetime(1899, 12, 30)
            return (origin + timedelta(days=value)).isoformat()
        return datetime.fromisoformat(str(value)).isoformat()


def integer(value, context, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or int(value) != value or value < minimum:
        raise WorkbookError(f"{context}: expected integer >= {minimum}, got {value!r}")
    return int(value)


def demands(value, prefix, unit):
    if value in (None, ""):
        return {}
    text = str(value).strip()
    pattern = rf"{prefix}(\d+)\s*[，,]\s*(\d+)\s*{unit}"
    items = re.findall(pattern, text)
    remainder = re.sub(pattern, "", text)
    if remainder.strip(" ;；\n\r\t"):
        raise WorkbookError(f"Unsupported {prefix} demand: {value!r}")
    out = {}
    for key, amount in items:
        key = key.zfill(3) if prefix == "班组" else prefix + str(int(key))
        if key in out:
            raise WorkbookError(f"Repeated {prefix} requirement: {value!r}")
        out[key] = int(amount)
    return out


def unique(rows, key, kind):
    values = [r[key] for r in rows]
    if len(values) != len(set(values)):
        raise WorkbookError(f"Duplicate {kind} identifier")


def import_factory(path):
    wb = SourceWorkbook(path)
    missing = set(REQUIRED) - set(wb.cells)
    if missing:
        raise WorkbookError(f"Missing sheets: {sorted(missing)}")
    widths=dict(zip(REQUIRED,(6,17,7,7,5,5)))
    # Additional case formulas describe transport/energy/setup extensions. Do
    # not evaluate them as if they were part of the six-sheet worker core.
    sheets = {name: wb.rows(name,max_columns=widths[name]) for name in REQUIRED}
    extensions={}
    for name,cells in wb.cells.items():
        extra={a:{"cached_value":v,"formula":wb.formulas[name].get(a)} for a,v in cells.items()
               if name not in widths or col_number(re.match(r"[A-Z]+",a).group())>widths[name]}
        if extra:extensions[name]=extra
    orders = []
    for rownum, r in enumerate(sheets["01任务表"][1:], 2):
        if not r[0]:
            continue
        orders.append({"id": str(integer(r[0], "order id", 1)), "operation_link": r[1],
                       "due": wb.date(r[2]), "name": r[3], "quantity": integer(r[4], "order quantity", 1),
                       "allowance_days": integer(r[5], "order allowance"), "source_row": rownum})
    operations = []
    for rownum, r in enumerate(sheets["02工序需求表"][1:], 2):
        if not r[1]:
            continue
        match = re.fullmatch(r"(\d+)人1组([0-9.]+)分钟1个", str(r[3]).strip())
        if not match:
            raise WorkbookError(f"Unrecognised processing-time text at row {rownum}: {r[3]}")
        workers, pt = int(match[1]), float(match[2])
        if pt <= 0:
            raise WorkbookError(f"Nonpositive processing time: {r[1]}")
        preds = [p.strip() for p in re.split(r"[；;,，]", str(r[13] or "")) if p.strip()]
        operations.append({"id": r[1], "name": r[2], "cycle_minutes": pt,
                           "time_text_workers": workers, "suggested_capacity_raw": r[4], "maximum_capacity_raw": r[5],
                           "external_workers_raw": r[6], "completed": integer(r[7], "completed"),
                           "quantity": integer(r[8], "operation quantity"), "due": wb.date(r[9]),
                           "allowance_raw": r[10], "earliest": wb.date(r[11]), "flag_raw": r[12],
                           "predecessors": preds, "materials": demands(r[14], "物料", "个"),
                           "equipment": demands(r[15], "设备", "个"), "crews": demands(r[16], "班组", "人"),
                           "source_row": rownum, "quantity_formula": wb.formulas["02工序需求表"].get(f"I{rownum}")})
    equipment = [{"id": r[0], "name": r[1], "total": integer(r[2], "equipment total"),
                  "available": integer(r[3], "available equipment"), "abnormal": integer(r[4], "abnormal equipment"),
                  "capability_raw": r[5], "occupancy_raw": r[6]} for r in sheets["04设备表"][1:] if r[0]]
    workers = []
    for r in sheets["05班组库"][1:]:
        if not r[2]:
            continue
        match = re.fullmatch(r"(\d+)分钟/日", str(r[4]))
        if not match:
            raise WorkbookError(f"Unrecognised worker calendar: {r[2]} {r[4]}")
        workers.append({"id": r[2], "team": str(r[0]).zfill(3), "team_name": r[1],
                        "skill_label": r[3], "minutes_per_day": int(match[1])})
    materials = [{"id": r[0], "name": r[1], "stock_raw": r[2], "secondary_raw": r[3],
                  "onsite_raw": r[4], "next_delivery": wb.date(r[5]), "post_delivery_cumulative_raw": r[6]}
                 for r in sheets["03物料表"][1:] if r[0]]
    parameters, milestones, breakpoints = {}, [], []
    parameter_rows = sheets["06参数与约束表"][1:]
    for r in parameter_rows:
        if r[0] == "节点约束":
            milestones.append({"operation": r[1], "due": wb.date(r[2]), "quantity": integer(r[3], "milestone quantity"), "description": r[4]})
        elif r[0] == "断点约束":
            breakpoints.append({"operation": r[1], "completed_threshold": integer(r[2], "breakpoint quantity"), "resume": wb.date(r[3]), "description": r[4]})
        elif r[0] and r[0] != "约束类型":
            parameters[r[0]] = wb.date(r[1]) if r[0] in ("开始日期", "结束日期") else r[1]
    for rows, key, kind in [(orders,"id","order"),(operations,"id","operation"),(workers,"id","worker"),
                            (equipment,"id","equipment"),(materials,"id","material")]:
        unique(rows,key,kind)
    data = {"schema_version": 1, "source": {"path": str(wb.path), "sha256": wb.sha256},
            "orders": orders, "operations": operations, "equipment": equipment, "workers": workers,
            "materials": materials, "parameters": parameters, "milestones": milestones, "breakpoints": breakpoints,
            "formula_audit": {"formula_count": sum(len(x) for x in wb.formulas.values()),
                              "evaluated_core_formula_count":len(wb.evaluated_formulas),
                              "cache_differences": wb.cache_differences},
            "uncompiled_extensions":extensions,
            "transport": None, "order_release_times": None, "worker_proficiency": None}
    return data


def audit_factory(data, definitions=None):
    errors, warnings = [], []
    ops = {o["id"]: o for o in data["operations"]}
    teams = Counter(w["team"] for w in data["workers"])
    successors=defaultdict(list)
    equipment = {e["id"]: e for e in data["equipment"]}
    materials = {m["id"]: m for m in data["materials"]}
    team_signatures = defaultdict(set)
    for w in data["workers"]:
        team_signatures[w["team"]].add((w["skill_label"], w["minutes_per_day"]))
    for op in ops.values():
        for p in op["predecessors"]:
            successors[p].append(op["id"])
            if p not in ops:
                errors.append(f"{op['id']}: unknown predecessor {p}")
        if op["completed"] > op["quantity"]:
            errors.append(f"{op['id']}: completed exceeds target")
        for team, n in op["crews"].items():
            if teams[team] < n:
                errors.append(f"{op['id']}: one crew needs {team}:{n}, only {teams[team]} listed")
        for eid, n in op["equipment"].items():
            if eid not in equipment or equipment[eid]["available"] < n:
                errors.append(f"{op['id']}: insufficient equipment {eid}:{n}")
        for mid in op["materials"]:
            if mid not in materials:
                errors.append(f"{op['id']}: unknown material {mid}")
        if sum(op["crews"].values()) != op["time_text_workers"]:
            warnings.append({"code":"additional_crew_requirement","operation":op["id"],
                             "time_text_workers":op["time_text_workers"],"actual_required":sum(op["crews"].values())})
    visiting, visited = set(), set()
    def visit(oid):
        if oid in visiting:
            raise WorkbookError(f"Precedence cycle includes {oid}")
        if oid in visited:
            return
        visiting.add(oid)
        for p in ops[oid]["predecessors"]:
            if p in ops:
                visit(p)
        visiting.remove(oid)
        visited.add(oid)
    try:
        for oid in ops:
            visit(oid)
    except WorkbookError as exc:
        errors.append(str(exc))
    for e in equipment.values():
        if e["available"] + e["abnormal"] != e["total"]:
            errors.append(f"{e['id']}: equipment counts do not reconcile")
    for x in data["milestones"] + data["breakpoints"]:
        if x["operation"] not in ops:
            errors.append(f"Unknown constrained operation {x['operation']}")
    missing = [
        {"field":"capacity_meaning", "question":"建议产能/最大产能是并行组数、日产量还是人数？"},
        {"field":"precedence_mode", "question":"整批前置还是逐件/BOM比例流转？数量比例和装配消耗关系是什么？"},
        {"field":"bom_edges", "question":"逐条确认BOM比例，以及分叉关系属于实际消耗还是进度前置。"},
        {"field":"material_consumption", "question":"首次投入需求按工序一次、按组还是按每件？三类库存是否重叠？累计交付数怎样转成增量？"},
        {"field":"outsourcing", "question":"外协可替代本班组熟练工已确认；仍需确认工序外协人数列的限制含义。费用若需优化则另补。"},
        {"field":"headcount_floor", "question":"每日保底30人包含待命人员还是必须实际加工？"},
        {"field":"order_to_operation", "question":"任务表工序号全部为空，12个目标如何分配工序数量和完工交期？"},
        {"field":"worker_assignment", "question":"工人全程占用还是仅上下料占用？同组个人效率/资质是否有差异？"},
    ]
    confirmed=definitions or {}
    missing=[r for r in missing if r["field"] not in confirmed]
    fanout={p:children for p,children in successors.items() if len(children)>1}
    for p,children in fanout.items():
        warnings.append({"code":"BOM_fanout_requires_edge_type","parent":p,"children":children,
                         "warning":"Inferring a consuming ratio independently from every target quantity would spend the full parent output once per branch"})
    return {"counts":{"orders":len(data["orders"]),"order_quantity":sum(o["quantity"] for o in data["orders"]),
                      "operations":len(ops),"workers":len(data["workers"]),"teams":len(teams),
                      "equipment_pools":len(equipment),"material_types":len(materials),
                      "multi_predecessor_operations":sum(len(o["predecessors"])>1 for o in ops.values()),
                      "multi_team_operations":sum(len(o["crews"])>1 for o in ops.values()),
                      "dated_operations":sum(o["due"] is not None for o in ops.values())},
            "team_sizes":dict(sorted(teams.items())), "dag_acyclic":len(visited)==len(ops),
            "fanout_operations":fanout,"confirmed_definitions":confirmed,
            "errors":errors,"warnings":warnings,"required_definitions":missing,
            "worker_identity_effect":"No proficiency/availability differences within each team in current workbook" if all(len(s)==1 for s in team_signatures.values()) else "Worker fields vary",
            "classification":"Known assembly precedence and resource-capacity planning; no observed dynamic order release or AGV data",
            "admission":"pending_business_definitions" if not errors else "invalid_source_data",
            "formal_training_allowed":False,"formula_audit":data["formula_audit"]}


def write_import(path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True,exist_ok=True)
    data = import_factory(path)
    definitions_path=out/"confirmed_definitions.json"
    definitions=json.loads(definitions_path.read_text(encoding="utf-8")) if definitions_path.exists() else {}
    audit = audit_factory(data,definitions.get("definitions",{}))
    (out/"factory_data.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"data_audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    pending = {"confirmed":False, "capacity_meaning":None,"precedence_mode":None,
               "material_consumption":None,"inventory_basis":None,"outsourcing":None,
               "headcount_floor":None,"worker_occupancy":None,"order_to_operation":None,
               "date_deadline":None,"objective":None}
    if not (out/"semantics.pending.json").exists():
        (out/"semantics.pending.json").write_text(json.dumps(pending,ensure_ascii=False,indent=2),encoding="utf-8")
    return data, audit

