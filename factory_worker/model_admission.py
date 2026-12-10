"""Validate an explicit BOM/model before any factory training can start."""
from collections import Counter,defaultdict
from fractions import Fraction
from .environment import DefinitionRequired


def validate_bom(data,edges):
    """All source precedence edges must be mapped; consuming branches conserve stock."""
    ops={o["id"]:o for o in data["operations"]}
    expected={(p,o["id"]) for o in ops.values() for p in o["predecessors"]}
    supplied=[(e["parent"],e["child"]) for e in edges]
    errors=[]
    if len(supplied)!=len(set(supplied)):
        errors.append("Duplicate BOM edge")
    if set(supplied)!=expected:
        errors.append("BOM edges must cover exactly the source precedence relationships")
    consumption=defaultdict(Fraction)
    for e in edges:
        p,c=e["parent"],e["child"]
        if p not in ops or c not in ops:
            errors.append("Unknown BOM operation");continue
        if e.get("type") not in ("consume","progress"):
            errors.append(f"Unspecified edge type: {p}->{c}");continue
        try:
            ratio=Fraction(str(e["ratio"]))
        except (ValueError,ZeroDivisionError,KeyError):
            errors.append(f"Invalid ratio: {p}->{c}");continue
        if ratio<=0:
            errors.append(f"Nonpositive ratio: {p}->{c}")
        if e["type"]=="consume":
            consumption[p]+=ratio*max(0,ops[c]["quantity"]-ops[c]["completed"])
        elif ratio*ops[c]["quantity"]>ops[p]["quantity"]:
            errors.append(f"Progress target cannot be supplied: {p}->{c}")
    for p,amount in consumption.items():
        if amount>ops[p]["quantity"]:
            errors.append(f"Consuming BOM overdraws {p}: requires {amount}, target {ops[p]['quantity']}")
    return {"valid":not errors,"errors":errors}


def candidate_edges(data):
    """Ratios are suggestions for review only; no physical edge type is invented."""
    ops={o["id"]:o for o in data["operations"]}
    return [{"parent":p,"child":o["id"],"ratio_candidate":str(Fraction(ops[p]["quantity"],o["quantity"])),
             "ratio":None,"type":None,"confirmed":False}
            for o in ops.values() for p in o["predecessors"]]


def require_reviewed_bundle(bundle):
    """Do not confuse data import or a confirmed flag with model validation."""
    if bundle.get("business_confirmed") is not True or not bundle.get("instance"):
        raise DefinitionRequired("Business definitions and an explicit unit-flow model are required; imported source data alone cannot start training")
    if bundle.get("source_workbook"):
        # This first delivery intentionally has no workbook-to-training compiler:
        # the source has unmapped order objectives and incomplete BOM semantics.
        # A custom instance cannot bypass that state by toggling a boolean.
        raise DefinitionRequired("Factory workbook training requires the reviewed BOM, order mapping and full constraint compiler; only explicit technical instances are admitted by this initial version")
    if bundle.get("objective")!="productive_makespan":
        raise DefinitionRequired("Only productive_makespan is implemented; order TTC needs order mappings")

