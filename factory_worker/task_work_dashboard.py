"""Read-only live view for the registered work-input paired study."""
from .paired_dashboard import HTML
from .delivery_dashboard import serve


def start_dashboard(root,total):
    page=HTML.replace('单厂房配对短训','剩余工作量输入配对短训').replace('原版 / EDD订单引导＋等待门控','基线 / 任务头绝对剩余工作量输入')
    page=page.replace('两个actor与共享critic联合更新。','两个版本均保留工人actor、EDD候选和等待门控；只有任务头是否接收新增工作量输入不同。')
    page=page.replace('<p id="message"></p>','<p id="message"></p><div class="cards" id="workers"></div>')
    page=page.replace("error.textContent=s.error??'';", "error.textContent=s.error??'';workers.innerHTML=(s.workers??[]).map(w=>'<div class=card><b>'+w.version+' / '+w.training_seed+'</b><br>'+w.phase+' · 回合 '+(w.episode??w.completed??'—')+'<br>决策 '+(w.current_decisions??0)+'</div>').join('');if(s.phase==='independent_test')message.textContent='独立测试 '+s.completed_test_results+' / '+s.total_test_results;")
    return serve(root,html=page.replace('TOTAL',str(total)))
