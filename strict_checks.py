"""Additional scientific consistency checks; no experiment data are changed here.

This validates a finite-spectrum, float64 numerical study. It is not a hardware
certificate or a proof that arbitrary corruptions can never pass.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
import scipy.linalg as la


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def finite(values, label):
    need(np.isfinite(np.asarray(values, dtype=float)).all(), f'Nonfinite {label}')


def close(actual, expected, label, rtol=1e-7, atol=1e-10):
    finite(actual, label); finite(expected, label+' reference')
    need(np.allclose(actual, expected, rtol=rtol, atol=atol), f'Mismatch: {label}')


def integers(values, label, minimum=0):
    a=np.asarray(values, dtype=float);finite(a,label)
    need(((a==np.floor(a)) & (a>=minimum)).all(), f'Invalid integer {label}')


def boolean(values, label):
    need(pd.Series(values).isin([True,False]).all(), f'Nonboolean {label}')


def path(root, name):
    need(isinstance(name,str) and bool(name), 'Invalid artifact path')
    f=(root/name).resolve()
    need(f.is_relative_to(root.resolve()) and f.is_file(), f'Unsafe/missing artifact: {name}')
    return f


def read(root,name):
    return pd.read_csv(path(root,name),float_precision='round_trip')


def full_response(phi, x):
    # Independent full multiplication, using row-vector evolution from the left.
    # This differs in traversal direction from the experiment implementation.
    z=np.sqrt(np.maximum(0.,1.-x*x));branches=[]
    for sign in (1.,-1.):
        a=np.full(x.shape,np.exp(sign*1j*phi[0]),complex);b=np.zeros_like(a)
        for ph in phi[1:]:
            an=(a*x+1j*b*z)*np.exp(sign*1j*ph)
            b=(1j*a*z+b*x)*np.exp(-sign*1j*ph);a=an
        branches.append(a)
    return (branches[0]-branches[1])/(2j)


def check_release(root, study, manifest):
    root=Path(root);mode=manifest['config']['mode'];full=mode=='full'
    need(mode in ('quick','full'),'Unknown mode')
    required={f'E{i}' for i in range(1,9)}
    need(set(manifest['requested'])==required and set(manifest['completed'])==required,
         'Release requires all E1-E8 experiments')

    # Cross-check raw rank observations against the declared bound.
    blocks=read(root,'E1_rank_hodlr_blocks.csv')
    for col in ('r0','r1','k'):
        if col in blocks:integers(blocks[col], 'E1 '+col)
    if {'r0','r1','k'}.issubset(blocks.columns):
        need((blocks.r1<=blocks.r0+blocks.k).all(),'E1 raw block rank violation')
    e2=read(root,'E2_scaling_timing.csv');fits=read(root,'E2_exponent_fits.csv')
    finite(fits.finite_range_loglog_slope,'E2 slopes')
    for r in fits.itertuples():
        g=e2[e2.family==r.family]
        slope=np.polyfit(np.log(g.N),np.log(g[r.quantity]),1)[0]
        close(r.finite_range_loglog_slope,slope,'E2 fitted slope')
    base=read(root,'E2_structured_baselines.csv')
    finite(base[['max_residual','max_F_abs_error']],'E2 baseline error')
    need(len(base)==(15 if full else 6),'Missing structured baseline rows')
    e3=read(root,'E3_convergence.csv')
    for r in e3.itertuples():
        tr=read(root,f'E3_{r.family}_seed{r.seed}_N{r.N}_{r.method}.csv')
        finite(tr[['fidelity','complement_fidelity','comp_fid_at_hybrid_stop','comp_fid_final','classical_fidelity','F_true','F_abs_error']], 'E3 trial data')
        integers(tr.trial,'E3 trial id')
        need(set(tr.trial)==set(range(30 if full else 8)),'Unexpected E3 trial IDs')
        for col in ('fidelity','complement_fidelity','comp_fid_at_hybrid_stop','comp_fid_final','classical_fidelity'):
            need(tr[col].between(-1e-10,1+1e-8).all(),'Invalid E3 fidelity')
        close(tr.complement_fidelity,tr.comp_fid_at_hybrid_stop,'E3 comp_fid alias',atol=1e-14)
        need(np.array_equal((tr.comp_fid_final>=r.target_fidelity).to_numpy(),tr.comp_converged.to_numpy()),'E3 comp_converged flag mismatch')
        close(r.comp_conv_rate,tr.comp_converged.mean(),'E3 complement convergence rate',atol=1e-12)
        close(r.fid_final_mean,tr.fidelity.mean(),'E3 mean fidelity')
        close(r.fid_final_min,tr.fidelity.min(),'E3 minimum fidelity')
        close(r.fid_quantum_only_mean,tr.complement_fidelity.mean(),'E3 complement fidelity at hybrid stop')
        close(r.fid_comp_at_hybrid_stop_mean,tr.comp_fid_at_hybrid_stop.mean(),'E3 comp_fid_at_hybrid_stop_mean')
        close(r.fid_comp_final_mean,tr.comp_fid_final.mean(),'E3 comp_fid_final_mean')
        close(r.fid_comp_final_min,tr.comp_fid_final.min(),'E3 comp_fid_final_min')
        close(r.fid_classical_only_mean,tr.classical_fidelity.mean(),'E3 classical fidelity')
        close(r.frac_classical_sufficient,(tr.classical_fidelity>=r.target_fidelity).mean(),'E3 classical sufficiency')
        if r.method in ('Standard_QSVT','Spectral_Correction_10pct'):
            need(np.array_equal(tr.converged.to_numpy(),tr.comp_converged.to_numpy()),'E3 undeflated hybrid vs comp mismatch')
            close(tr.fidelity,tr.comp_fid_final,'E3 undeflated fid vs comp_fid_final',atol=1e-12)
        good=tr[tr.converged]
        if len(good):
            finite(good.first_grid_degree,'E3 converged degrees')
            close(r.d_median_if_conv,good.first_grid_degree.median(),'E3 median degree')
        good_c=tr[tr.comp_converged]
        if len(good_c):
            finite(good_c.comp_first_grid_degree,'E3 comp converged degrees')
            close(r.d_median_comp_if_conv,good_c.comp_first_grid_degree.median(),'E3 median comp degree')
        else:
            need(pd.isna(r.d_median_comp_if_conv),'E3 non-NaN d_median_comp_if_conv with 0 comp converged')
    e4=read(root,'E4_spai.csv')
    for col in ('ratio','kappa_Q_ratio','kappa_spai'):
        need(not e4[col].isna().any(),'NaN E4 '+col)
        need((e4[col]>=0).all(),'Negative E4 '+col)

    # E5: CSV totals, component budgets and raw samples must agree.
    iso=read(root,'E5_isolated_terms.csv')
    ok=iso.status.isin(['NUMERICAL_BOUND_PASS','ROUNDOFF_LIMITED'])
    finite(iso.loc[ok,['measured','bound']],'E5 finite-assumption rows')
    need((iso.loc[ok,['measured','bound']]>=0).all().all(),'Negative E5 values')
    comb=read(root,'E5_combined_216.csv')
    need(len(comb)==(216 if full else 36),'Unexpected E5 configuration count')
    keys=['family','N','k','r_h','m','sigma']
    need(not comb.duplicated(keys).any(),'Duplicate E5 configuration')
    need(set(comb.run_idx)==set(range(len(comb))),'E5 run index mismatch')
    need(comb.certified.eq(True).all(),'E5 combined assumptions not satisfied')
    terms=comb[['eps_dec','eps_H','eps_poly','eps_zne','eps_shot']].to_numpy(float)
    finite(terms,'E5 component bounds');need((terms>=0).all(),'Negative E5 bound')
    close(comb.bound,terms.sum(axis=1),'E5 component sum',rtol=1e-10,atol=1e-13)
    with np.load(path(root,'E5_combined_draws.npz'),allow_pickle=False) as a:
        need(np.array_equal(a['run_idx'],comb.run_idx),'E5 NPZ run index order')
        for key in ('err_draws','noise_draws'):
            need(a[key].shape==(len(comb),200),'E5 draw shape mismatch')
            finite(a[key], 'E5 '+key)
        need(a['bounds'].shape==a['det_errs'].shape==(len(comb),),'E5 vector shape')
        finite(a['det_errs'],'E5 deterministic errors')
        close(a['bounds'],comb.bound,'E5 CSV/NPZ bounds',rtol=1e-10,atol=1e-13)
        errors=np.abs(a['det_errs'][:,None]+a['noise_draws'])
        close(errors,a['err_draws'],'E5 raw errors',rtol=1e-10,atol=1e-13)
        close(np.mean(errors<=comb.bound.to_numpy()[:,None],axis=1),comb.coverage,'E5 coverage',atol=1e-13)
        close(np.median(errors,axis=1)/comb.bound,comb.tightness,'E5 tightness')
    finite(comb[['F_true','F_abs','alpha_orig','alpha_spectral','alpha_ratio']],'E5 scalars')
    close(comb.alpha_spectral/comb.alpha_orig,comb.alpha_ratio,'E5 normalization ratio')

    # E6: independently reconstruct full operator action and every budget component.
    circuits=read(root,'E6_qsp_circuit.csv');shots=read(root,'E6_shot_noise.csv');costs=read(root,'E6_fixed_accuracy_cost.csv');prosp_trials=read(root,'E6_prospective_trials.csv')
    need(not costs.duplicated(['exp_id','absolute_tolerance']).any(),'Duplicate E6 cost rows')
    expected_sampled=set();info={}
    scalar_plan=study.build_e6_plan(mode)[1]
    need((circuits.run_kind=='scalar_budget').sum()==len(scalar_plan),'Scalar plan missing')
    for r in circuits.itertuples():
        need(set(costs.loc[costs.exp_id==r.exp_id,'absolute_tolerance'])=={.01,.001},'Missing tolerance cost rows')
        close(r.ideal_oracle_queries_per_shot,r.poly_degree_d,'Per-shot shared-signal query convention',atol=0,rtol=0)
        if r.status!='SYNTHESIZED':
            continue
        needed=['F_true','F_estimate','F_abs_error','scalar_scale','active_gap_min','unitarity_err','norm_err',
                'gamma','alpha_encoding','alpha_spectral','target_rel_err','deterministic_budget','deterministic_budget_gap']
        finite([getattr(r,k) for k in needed], 'E6 synthesized fields')
        need(r.unitarity_checked is True or r.unitarity_checked==True,'Synthesized unitarity not checked')
        need(0<=r.unitarity_err<=1e-8 and 0<=r.norm_err<=1e-8,'Failed E6 unitary/norm check')
        with np.load(path(root,r.phase_file),allow_pickle=False) as a:
            Q=a['Q'];b=a['b'];lam=a['lam'];phi=a['phases'];co=a['coefficients']
            alpha=float(a['alpha']);gamma=float(a['gamma']);saved_block=a['block_00']
        N=int(r.N);k=int(r.k_defl)
        need(Q.shape==(N,k) and b.shape==(N,) and lam.shape==(k,), 'E6 artifact shape')
        finite(lam,'E6 lam');finite([alpha,gamma],'E6 scales');finite(saved_block.real,'E6 block real');finite(saved_block.imag,'E6 block imaginary')
        need(saved_block.shape==(N,) and alpha>0 and gamma>0,'Invalid E6 artifact scales')
        if k:need((lam!=0).all(),'Zero selected eigenvalue')
        A=study.make_matrix(r.family,N);P=np.eye(N)-Q@Q.T
        Ap=P@A@P;Ap=(Ap+Ap.T)/2
        if k:close(lam,np.einsum('ij,ij->j',Q,A@Q),'E6 Rayleigh values')
        close(Q.T@Q,np.eye(k),'E6 orthonormality',atol=1e-8)
        close(alpha,la.norm(Ap,2),'E6 spectral normalization')
        close([r.alpha_spectral,r.alpha_encoding],alpha,'E6 declared normalization')
        x,V=la.eigh(Ap/alpha)
        need(np.max(abs(x))<=1+1e-10,'E6 operator is not a contraction before clipping')
        keep=np.argsort(abs(x))[k:];gap=float(np.min(abs(x[keep]))*alpha)
        need(gap>1e-13*alpha,'E6 numerically unresolved active gap')
        close(gap,r.active_gap_min,'E6 gap')
        xc=np.clip(x,-1,1);cf=np.zeros(2*len(co));cf[1::2]=co
        polynomial=np.polynomial.chebyshev.chebval(xc,cf)
        f=full_response(phi,xc);eta=float(np.max(abs(f-polynomial)))
        need(eta<=1e-8,'E6 full operator mismatch')
        residual=float(np.max(abs(xc[keep]*polynomial[keep]/gamma-1)))
        need(residual<=r.target_rel_err+1e-8,'E6 retained-spectrum polynomial error')
        bp=P@b;bn=float(la.norm(bp));bh=bp/bn;weights=V.T@bh
        block=V@(f*weights);succ=float(np.vdot(block,block).real)
        need(succ>0 and succ<=1+1e-8,'E6 success probability')
        cond=abs(block)**2/succ
        Fnull=float(np.sum((Q.T@b)**2/lam)) if k else 0.
        scale=bn**2/(gamma*alpha);signal=float(np.vdot(bh,block).real);p0=(1+signal)/2
        Ftrue=float(b@la.solve(A,b));Fest=Fnull+scale*signal
        Fest_saved=Fnull+scale*float(np.vdot(bh,saved_block).real)
        close(Ftrue,r.F_true,'E6 exact scalar',atol=1e-8)
        close(Fest_saved,r.F_estimate,'E6 saved-state scalar',atol=1e-8)
        close(abs(r.F_estimate-Ftrue),r.F_abs_error,'E6 absolute scalar error',atol=1e-8)
        close(scale,r.scalar_scale,'E6 scale');close(succ,r.P_succ,'E6 probability',atol=1e-8)
        W=float(np.sum((V[:,keep].T@bp)**2/abs(x[keep]*alpha)))
        Wgap=bn**2/gap;rel=max(float(r.target_rel_err),residual)
        invA=1./float(np.min(abs(la.eigvalsh(A))))
        A0=(Q*lam[None,:])@Q.T+Ap;invA0=1./float(np.min(abs(la.eigvalsh(A0))))
        dec=float(la.norm(b)**2*invA*invA0*la.norm(A-A0,2))
        evaldiff=float(la.norm(saved_block-block))
        allowance=1e-10*max(1.,la.norm(b)**2*invA,scale)
        components=dict(W_perp_oracle=W,W_gap_upper=Wgap,relative_budget=rel,
                        poly_bias_bound_oracle=rel*W,poly_bias_bound_gap=rel*Wgap,
                        decoupling_bound=dec,qsp_bias_bound=scale*eta,
                        evaluation_discrepancy_budget=scale*evaldiff,numerical_allowance=allowance)
        # Reordering the QSP multiplication changes roundoff at ~1e-13; tolerate
        # this explicitly, never tolerate a missing macroscopic budget component.
        for key,value in components.items():
            atol=1e-9 if key in ('qsp_bias_bound','evaluation_discrepancy_budget','decoupling_bound') else 1e-10
            close(getattr(r,key),value,'E6 '+key,atol=atol,rtol=1e-5)
        # Sum stored independently checked components: deterministic replay must
        # not require identical floating-point traversal of two implementations.
        B=r.decoupling_bound+r.poly_bias_bound_oracle+r.qsp_bias_bound+r.evaluation_discrepancy_budget+r.numerical_allowance
        Bgap=B-r.poly_bias_bound_oracle+r.poly_bias_bound_gap
        close(r.deterministic_budget,B,'E6 total deterministic budget',rtol=1e-10,atol=1e-13)
        close(r.deterministic_budget_gap,Bgap,'E6 total gap budget',rtol=1e-10,atol=1e-13)
        need(r.F_abs_error<=B+1e-8,'Observed bias exceeds model budget')
        info[r.exp_id]=dict(row=r,Ftrue=Ftrue,Fnull=Fnull,scale=scale,p0=p0,pcond=cond,succ=succ,B=B,Bgap=Bgap)
        if r.run_kind=='scalar_budget' or (N in (64,128) and r.family in ('BIE_log_kernel','BIE_log_kernel_SPD','Financial_hierarchical')):
            expected_sampled.add(r.exp_id)
    need(set(shots.exp_id)==expected_sampled,'Unexpected/missing sampled cases')
    nreps=30 if full else 10
    empirical={}
    for eid in expected_sampled:
        z=info[eid];r=z['row'];sub=shots[shots.exp_id==eid]
        need(set(sub.n_shots)=={1000,10000,100000,1000000} and len(sub)==4,'Shot budget set mismatch')
        need(sub.trial_file.nunique()==sub.hist_file.nunique()==1,'Inconsistent trial/histogram files')
        tr=read(root,sub.trial_file.iloc[0]);need(len(tr)==4*nreps,'Unexpected raw trial count')
        need(tr.exp_id.eq(eid).all(),'Raw trial ID mismatch')
        for name in ('shots','replicate','hadamard_hits','postselected'):integers(tr[name],name)
        finite(tr[['F_true','F_estimate','F_null','scalar_scale']],'E6 raw trial scalars')
        close(tr.F_null,z['Fnull'],'E6 trial classical scalar');close(tr.scalar_scale,z['scale'],'E6 trial scale')
        close(tr.F_true,z['Ftrue'],'E6 trial exact scalar',atol=1e-8)
        with np.load(path(root,sub.hist_file.iloc[0]),allow_pickle=False) as a:
            counts=a['hist_counts'];budgets=a['shot_budgets'];cond=a['p_cond']
        need(counts.shape==(4,nreps,r.N),'Histogram dimensions')
        integers(counts,'histograms');need(set(budgets)==set(sub.n_shots),'Histogram budget set')
        close(cond,z['pcond'],'Histogram operator-derived conditional probability',atol=1e-8)
        for sr in sub.itertuples():
            g=tr[tr.shots==sr.n_shots].sort_values('replicate')
            need(set(g.replicate)==set(range(nreps)) and len(g)==nreps,'Raw replicate IDs')
            need((g.hadamard_hits<=g.shots).all() and (g.postselected<=g.shots).all(),'Counts exceed shot budget')
            F=z['Fnull']+z['scale']*(2*g.hadamard_hits.to_numpy()/sr.n_shots-1)
            err=abs(F-z['Ftrue']);close(F,g.F_estimate,'Raw estimator',atol=1e-8)
            vals=dict(F_abs_error_mean=float(err.mean()),F_abs_error_std=float(err.std()),
                      F_abs_error_p95=float(np.quantile(err,.95)),F_std_emp=float(F.std()),
                      hadamard_p0=z['p0'],scalar_scale=z['scale'],F_exact=z['Ftrue'],
                      bias_abs=abs(z['Fnull']+z['scale']*(2*z['p0']-1)-z['Ftrue']),
                      F_std_pred=2*z['scale']*np.sqrt(z['p0']*(1-z['p0'])/sr.n_shots))
            for key,value in vals.items():close(getattr(sr,key),value,'E6 shot '+key,atol=1e-8)
            close(sr.signal_queries_per_budget,sr.n_shots*r.ideal_oracle_queries_per_shot,'E6 sampled query total',atol=0,rtol=0)
            need(sr.n_reps==nreps,'Reported replicate count')
            ci=counts[np.where(budgets==sr.n_shots)[0][0]];tot=ci.sum(axis=1)
            need(np.array_equal(tot,g.postselected),'Histogram totals')
            hf=[np.sum(np.sqrt(c/n*cond))**2 for c,n in zip(ci,tot) if n>0]
            close(sr.dist_fidelity_mean,np.mean(hf),'Histogram fidelity mean',atol=1e-8)
            close(sr.dist_fidelity_std,np.std(hf),'Histogram fidelity std',atol=1e-8)
            if sr.n_shots==1000000:empirical[eid]=(float(np.quantile(err,.95)),err)
    for cr in costs.itertuples():
        need(cr.exp_id in set(circuits.exp_id),'Unknown cost identifier')
        row=circuits[circuits.exp_id==cr.exp_id].iloc[0]
        if cr.exp_id not in info:
            need(cr.prospective_status==row.status,'Unsynthesized cost status')
            need(pd.isna(cr.prospective_shots) and pd.isna(cr.prospective_signal_calls),'Unexecuted circuit has budget')
            continue
        z=info[cr.exp_id];r=z['row'];B=z['B'];tol=cr.absolute_tolerance
        for key in ('poly_bias_bound_oracle','poly_bias_bound_gap','deterministic_budget','deterministic_budget_gap','scalar_scale','ideal_oracle_queries_per_shot','poly_degree_d'):
            close(getattr(cr,key),getattr(r,key),'E6 cost/circuit '+key,atol=1e-12)
        close(cr.observed_poly_bias,r.F_abs_error,'E6 observed reconstruction bias')
        headroom=tol-B;expected=headroom>0
        need(cr.deterministic_budget_below_target==expected,'Cost headroom flag')
        if expected:
            need(cr.prospective_status=='PROSPECTIVE_BUDGET_COMPUTED','Wrong prospective status')
            n=max(1,math.ceil(2*z['scale']**2*math.log(40)/headroom**2))
            close(cr.prospective_shots,n,'Prospective shots',atol=1,rtol=1e-10)
            close(cr.prospective_signal_calls,n*r.ideal_oracle_queries_per_shot,'Prospective queries',atol=r.poly_degree_d,rtol=1e-10)
        else:
            need(cr.prospective_status=='DETERMINISTIC_BUDGET_EXCEEDS_TARGET','Wrong exceeded-budget status')
            need(pd.isna(cr.prospective_shots),'Invalid computed shot budget')
        if cr.exp_id in empirical:
            p95,errs=empirical[cr.exp_id]
            close(cr.sampled_p95_abs_err,p95,'Cost empirical p95',atol=1e-8)
            need(cr.empirical_p95_within_target==(p95<=tol),'False empirical target flag')
            need(cr.max_sampled_shots==1000000,'Cost sampled shot budget')
        else:
            need(pd.isna(cr.sampled_p95_abs_err) and not cr.empirical_p95_within_target,'Unsampled case marked achieved')
        if cr.prosp_val_status=='SAMPLED_AT_PROSPECTIVE_BUDGET':
            need(cr.prospective_status=='PROSPECTIVE_BUDGET_COMPUTED','Prospective demo without computed budget')
            pt_sub=prosp_trials[(prosp_trials.exp_id==cr.exp_id)&np.isclose(prosp_trials.absolute_tolerance,tol)].sort_values('replicate')
            exp_preps=200 if full else 50
            need(len(pt_sub)==exp_preps and set(pt_sub.replicate)==set(range(exp_preps)),'Prospective trial replicate mismatch')
            need(int(cr.prosp_val_reps)==exp_preps,'Reported prosp_val_reps mismatch')
            integers(pt_sub.hadamard_hits,'prospective hadamard hits')
            need((pt_sub.hadamard_hits<=int(cr.prospective_shots)).all(),'Prospective hits exceed budget')
            need((pt_sub.prospective_shots==int(cr.prospective_shots)).all(),'Prospective trial shot count mismatch')
            Fp=z['Fnull']+z['scale']*(2.0*(pt_sub.hadamard_hits.to_numpy(float)/float(cr.prospective_shots))-1.0)
            ep=np.abs(Fp-z['Ftrue'])
            close(Fp,pt_sub.F_estimate,'Prospective trial F_estimate',atol=1e-8)
            close(ep,pt_sub.abs_error,'Prospective trial abs_error',atol=1e-8)
            need(np.array_equal((ep<=tol),pt_sub.within_tolerance.to_numpy()),'Prospective within_tolerance mismatch')
            close(cr.prosp_emp_abs_err_mean,float(ep.mean()),'Prospective emp mean',atol=1e-8)
            close(cr.prosp_emp_abs_err_std,float(ep.std()),'Prospective emp std',atol=1e-8)
            close(cr.prosp_emp_abs_err_p95,float(np.quantile(ep,0.95)),'Prospective emp p95',atol=1e-8)
            close(cr.prosp_emp_abs_err_max,float(ep.max()),'Prospective emp max',atol=1e-8)
            cov_rec=float(np.mean(ep<=tol))
            close(cr.prosp_emp_coverage_at_tol,cov_rec,'Prospective empirical coverage',atol=1e-12)
            need(bool(cr.prosp_emp_coverage_ge_95)==(cov_rec>=0.95),'Prospective coverage>=95% flag mismatch')
            if cr.run_kind=='scalar_budget' and np.isclose(tol,0.01):
                need(cov_rec>=0.95,'Scalar-budget prospective stopping-rule demo fell below 95% coverage')
        elif cr.run_kind=='scalar_budget' and np.isclose(tol,0.01):
            raise ValueError(f'Scalar-budget case at tol=0.01 missing prospective validation: {cr.exp_id}')
    e8=read(root,'E8_perturbation.csv');raw=read(root,'E8_random_draws.csv')
    finite(e8[['measured_A','bound_A','measured_Ap','bound_Ap']],'E8 bounds')
    for r in e8.itertuples():
        g=raw[(raw.family==r.family)&np.isclose(raw.nu_A,r.nu_A)]
        close(g.err_Ap.median(),r.typical_random_Ap,'E8 projected random median')
