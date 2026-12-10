"""Independent algebra/ordering diagnostics for the frozen paper decoder."""
import hashlib
import numpy as np
import torch
import diagnose_v8_breakdown_ms as d

OUT=d.ROOT/'experiments/lowlevel_diagnosis_20261103'

def main():
    d.runner.ex.prepare();d.configure('nominal',dict(jnew=100))
    rng=np.random.default_rng(2026110302)
    n=10000
    # Two available machines: machine 0 has the lower queue workload (SCTM=1),
    # machine 1 has the shorter own delivery+processing time (SDPT=1).
    f=torch.tensor([[[.5,0.,1.,1.],[.5,1.,0.,0.]]],dtype=torch.float32)
    raw=torch.from_numpy(rng.normal(size=(n,3)).astype(np.float32))
    mask=torch.ones(n,2)
    with torch.no_grad():
        full=d.tm.candidate_logits('machine',raw,f,mask,1.)
        permuted=d.tm.candidate_logits('machine',raw,f.flip(1),mask,1.)
        d.sa.set_ablations(('ms',))
        off=d.tm.candidate_logits('machine',raw,f,mask,1.)
        off_permuted=d.tm.candidate_logits('machine',raw,f.flip(1),mask,1.)
        d.sa.set_ablations(())
        a=full.argmax(-1).numpy();b=1-permuted.argmax(-1).numpy()
        c=off.argmax(-1).numpy();e=1-off_permuted.argmax(-1).numpy()
        assert np.all(a==0)
        # Independent NumPy Eq.(18)+(20), for nondegenerate machine weights.
        x=np.asarray(f[0,:,:3])@raw.numpy().T
        span=np.ptp(x,axis=0)
        stable=span>1e-4
        y=(x[:,stable]-x[:,stable].min(0))/(span[stable]+1e-12)
        expected=(y+np.asarray(f[0,:,3])[:,None]).argmax(0)
        np.testing.assert_array_equal(a[stable],expected)
        # Task theorem: final learned priority lies within [0,1], so a candidate
        # >0.2 below the best SEAT cannot overcome the fixed TS=5 term.
        tf=torch.tensor([[[0.,0.,0.,0.,0.,1.],[1.,1.,1.,1.,1.,.7]]])
        traw=torch.from_numpy(rng.normal(size=(n,5)).astype(np.float32))
        ts=d.tm.candidate_logits('task',traw,tf,mask,1.)
        assert bool(torch.all(ts.argmax(-1)==0))
    result=dict(status='passed',draws=n,source_hash=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
        machine_fixture=f[0].tolist(),with_ms_first_machine_fraction=float(np.mean(a==0)),
        with_ms_top_tie_fraction=float(np.mean(full[:,0].numpy()==full[:,1].numpy())),
        with_ms_physical_choice_changed_by_row_permutation=float(np.mean(a!=b)),
        without_ms_physical_choice_changed_by_row_permutation=float(np.mean(c!=e)),
        independent_numpy_checked=int(np.sum(stable)),task_TS_gap_bound=.2,
        task_fixture_all_draws_same_choice=True,
        algebra='Two candidates: minmax learned priority plus SCTM is [1,1] under opposed preferences; argmax selects the first row.',
        interpretation='Decoder geometry and tie ordering, not proof of a coding error. Fixtures are not shop evaluation schedules.',
        training_episodes_added=0)
    d.atomic(OUT/'decoder_geometry.json',result);print(result,flush=True)

if __name__=='__main__':main()
