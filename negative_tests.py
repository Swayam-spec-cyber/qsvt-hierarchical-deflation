"""Regression tests that corrupt disposable copies and require specific rejections.

Always verify the untouched release first. A missing source, unrelated exception,
syntax error or import error does NOT count as a successful corruption test.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd
from verify_release import verify


def edit(root, file, fn):
    f=root/file;df=pd.read_csv(f,float_precision='round_trip');fn(df);df.to_csv(f,index=False)


def phase(root,symmetric=False):
    c=pd.read_csv(root/'E6_qsp_circuit.csv');name=c[c.status=='SYNTHESIZED'].iloc[0].phase_file
    f=root/name
    with np.load(f,allow_pickle=False) as a: obj={k:a[k].copy() for k in a.files}
    obj['phases'][-1]+=.3
    if symmetric:obj['phases'][0]+=.3
    np.savez_compressed(f,**obj)


def selected_field(root,col,value):
    def change(df):df.loc[df.status=='SYNTHESIZED',col]=value
    edit(root,'E6_qsp_circuit.csv',change)


def drop_shots(root):
    f=root/'E6_shot_noise.csv';df=pd.read_csv(f,float_precision='round_trip')
    df[df.run_kind!='scalar_budget'].to_csv(f,index=False)


def duplicate(root):
    f=root/'E6_qsp_circuit.csv';df=pd.read_csv(f,float_precision='round_trip')
    pd.concat([df,df.iloc[[0]]]).to_csv(f,index=False)


def fake_percentiles(root):
    edit(root,'E6_shot_noise.csv',lambda df:df.__setitem__('F_abs_error_p95',0.))
    def f(df):df['sampled_p95_abs_err']=0.;df['empirical_p95_within_target']=True
    edit(root,'E6_fixed_accuracy_cost.csv',f)


def fake_budget(root):
    def f(df):
        for i,r in df.iterrows():
            if np.isfinite(r.scalar_scale):
                n=max(1,math.ceil(2*r.scalar_scale**2*math.log(40)/r.absolute_tolerance**2))
                df.loc[i,['deterministic_budget','prospective_status','prospective_shots','prospective_signal_calls']]=[
                    0.,'PROSPECTIVE_BUDGET_COMPUTED',n,n*r.ideal_oracle_queries_per_shot]
                df.loc[i,'deterministic_budget_below_target']=True
    edit(root,'E6_fixed_accuracy_cost.csv',f)


def wrong_queries(root):
    edit(root,'E6_shot_noise.csv',lambda df:df.__setitem__('signal_queries_per_budget',2*df.signal_queries_per_budget))


def main(directory):
    root=Path(directory).resolve();verify(root)
    tests=[
        ('last_phase',lambda d:phase(d),('not symmetric',)),
        ('symmetric_phases',lambda d:phase(d,True),('Full-sequence QSP operator error',)),
        ('missing_scalar_shots',drop_shots,('Missing required shot budget',)),
        ('duplicate_circuit',duplicate,('Duplicate exp_id',)),
        ('unsafe_path',lambda d:selected_field(d,'phase_file','../../etc/passwd'),('Path traversal',)),
        ('zero_E5_csv_bounds',lambda d:edit(d,'E5_combined_216.csv',lambda x:x.__setitem__('bound',0.)),('E5 component sum','E5 CSV/NPZ bounds')),
        ('NaN_reference_scalar',lambda d:selected_field(d,'F_true',np.nan),('Nonfinite E6 synthesized fields',)),
        ('failed_unitarity',lambda d:selected_field(d,'unitarity_err',1.),('Failed E6 unitary/norm check',)),
        ('fabricated_percentiles',fake_percentiles,('E6 shot F_abs_error_p95','Cost empirical p95')),
        ('zero_total_budget',fake_budget,('E6 cost/circuit deterministic_budget',)),
        ('wrong_query_total',wrong_queries,('E6 sampled query total',)),
        ('fabricated_e3_comp_conv',lambda d:edit(d,'E3_convergence.csv',lambda x:x.__setitem__('comp_conv_rate',1.0-x['comp_conv_rate'])),('E3 complement convergence rate',)),
        ('fabricated_prospective_coverage',lambda d:edit(d,'E6_fixed_accuracy_cost.csv',lambda x:x.__setitem__('prosp_emp_coverage_at_tol',np.where(x.prosp_val_status=='SAMPLED_AT_PROSPECTIVE_BUDGET',0.5,x.prosp_emp_coverage_at_tol))),('Prospective empirical coverage',)),
    ]
    records=[]
    for name,mutator,messages in tests:
        with tempfile.TemporaryDirectory(prefix='qst_negative_') as td:
            dst=Path(td)/'copy';shutil.copytree(root,dst);mutator(dst)
            try:verify(dst,verbose=False)
            except ValueError as ex:
                message=str(ex)
                if not any(m in message for m in messages):
                    raise RuntimeError(f'{name}: failed for unrelated reason: {message}') from ex
                records.append(dict(test=name,status='EXPECTED_REJECTION',reason=message))
                print('PASS:',name,'—',message,flush=True)
            else:raise RuntimeError('Verifier accepted corrupted release: '+name)
    (root/'negative_test_results.json').write_text(json.dumps(records,indent=2))
    print(f'All {len(records)} negative tests rejected the intended corruption.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);main(p.parse_args().directory)
