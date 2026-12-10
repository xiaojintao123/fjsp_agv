"""Frozen-model AGV factorial contracts; all v32 artifacts remain read-only."""
import candidate_common_v32 as old

ROOT=old.ROOT
STAGE=ROOT/'experiments/agv_residual_sampling_20261118'
RESEARCH=STAGE/'research'
read,sha,atomic=old.read,old.sha,old.atomic
RESIDUALS=('on','off')
SAMPLERS=('greedy','softmax','mix5','gaussian')
CONFIRM_ARMS=('attention','zero','bounded','original','Lei')


def verify():
    old.verify()
    p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for name,digest in p['source_sha256'].items():
        assert sha(ROOT/name)==digest==sha(STAGE/'source'/name),name
    for key,ref in p['checkpoints'].items():
        path=ROOT/ref['path']
        assert sha(path/'checkpoint_manifest.json')==ref['manifest_sha256'],key
    return p


def devpath(seed,case,instance,residual,sampler,rep):
    return STAGE/'development'/f'seed_{seed}'/f'c{case}_i{instance}_{residual}_{sampler}_r{rep}.json'


def confirmpath(arm,seed,case,instance):
    return STAGE/'confirmation'/arm/f'seed_{seed}'/f'c{case}_i{instance}.json'
