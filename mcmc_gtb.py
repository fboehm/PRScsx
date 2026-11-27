#!/usr/bin/env python

"""
Markov Chain Monte Carlo (MCMC) sampler for cross-ethnic polygenic prediction with continuous shrinkage (CS) priors - PRS-CSx.

"""


import numpy as np
from scipy import linalg 
from numpy import random
import gigrnd


def mcmc(a, b, phi, snp_dict, beta_mrg, frq_dict, idx_dict, n, ld_blk, blk_size, n_iter, n_burnin, thin, pop, chrom, out_dir, out_name, meta, write_pst, seed, psi_cap='clamp'):
    # psi_cap (experimental, branch exp/uncapped-psi): 'clamp' (default, PRS-CS/PRS-CSx)
    # sets draws of the local shrinkage psi_j above 1 to 1; 'none' leaves psi_j on (0, inf),
    # the untruncated gamma-gamma prior, whose delta update is the same conjugate draw.
    # A comparator for PRScsx_mt's mvcs run with psi_cap='none'.
    if psi_cap not in ('clamp', 'none'):
        raise ValueError("psi_cap must be 'clamp' or 'none'")
    print('... MCMC ...')

    # seed
    if seed != None:
        random.seed(seed)

    # derived stats
    n_pst = int((n_iter-n_burnin)/thin)
    n_pop = len(pop)
    p_tot = len(snp_dict['SNP'])

    p = {}
    n_blk = {}
    het = {}
    for pp in range(n_pop):
        p[pp] = len(beta_mrg[pp])
        n_blk[pp] = len(ld_blk[pp])
        het[pp] = np.sqrt(2.0*frq_dict[pp]*(1.0-frq_dict[pp]))

    n_grp = np.zeros((p_tot,1))
    for jj in range(p_tot):
        for pp in range(n_pop):
            if jj in idx_dict[pp]:
                n_grp[jj] += 1

    # initialization
    beta = {}
    sigma = {}
    for pp in range(n_pop):
        beta[pp] = np.zeros((p[pp],1))
        sigma[pp] = 1.0

    psi = np.ones((p_tot,1))

    if phi == None:
        phi = 1.0; phi_updt = True
    else:
        phi_updt = False

    if (write_pst == 'TRUE') and (meta == 'TRUE'):
        beta_pst = {}
        for pp in range(n_pop):
            beta_pst[pp] = np.zeros((p[pp],n_pst))

    # space allocation
    beta_est = {}
    beta_sq_est = {}
    sigma_est = {}
    for pp in range(n_pop):
        beta_est[pp] = np.zeros((p[pp],1))
        beta_sq_est[pp] = np.zeros((p[pp],1))
        sigma_est[pp] = 0.0

    psi_est = np.zeros((p_tot,1))
    phi_est = 0.0

    # MCMC
    qq = 0
    for itr in range(1,n_iter+1):
        if itr % 100 == 0:
            print('--- iter-' + str(itr) + ' ---')

        for pp in range(n_pop):
            mm = 0; quad = 0.0
            psi_pp = psi[idx_dict[pp]]
            for kk in range(n_blk[pp]):
                if blk_size[pp][kk] == 0:
                    continue
                else:
                    idx_blk = range(mm,mm+blk_size[pp][kk])
                    dinvt = ld_blk[pp][kk]+np.diag(1.0/psi_pp[idx_blk].T[0])
                    dinvt_chol = linalg.cholesky(dinvt)
                    beta_tmp = linalg.solve_triangular(dinvt_chol, beta_mrg[pp][idx_blk], trans='T') \
                               + np.sqrt(sigma[pp]/n[pp])*random.randn(len(idx_blk),1)
                    beta[pp][idx_blk] = linalg.solve_triangular(dinvt_chol, beta_tmp, trans='N')
                    quad += np.dot(np.dot(beta[pp][idx_blk].T, dinvt), beta[pp][idx_blk])
                    mm += blk_size[pp][kk]

            err = max(n[pp]/2.0*(1.0-2.0*sum(beta[pp]*beta_mrg[pp])+quad), n[pp]/2.0*sum(beta[pp]**2/psi_pp))
            sigma[pp] = 1.0/random.gamma((n[pp]+p[pp])/2.0, 1.0/err)

        delta = random.gamma(a+b, 1.0/(psi+phi))

        xx = np.zeros((p_tot,1))
        for pp in range(n_pop):
            xx[idx_dict[pp]] += n[pp]*beta[pp]**2/sigma[pp]

        for jj in range(p_tot):
            while True:
                try:
                    psi[jj] = gigrnd.gigrnd(float(a-0.5*n_grp[jj,0]), float(2.0*delta[jj,0]), float(xx[jj,0]))
                except:
                    continue
                else:
                    break
        if psi_cap == 'clamp':
            psi[psi>1] = 1.0
        # Overflow guard on the lower tail of psi. Once the GIG shape a-0.5*n_grp
        # goes negative (a < 0.5 at n_grp=1), the psi -> beta -> xx -> psi feedback
        # can run a null SNP's psi below 1/float64_max = 5.563e-309; from there
        # 1.0/psi is inf, dinvt below is non-finite and linalg.cholesky raises
        # "array must not contain infs or NaNs". psi reaching exactly 0 is worse:
        # gigrnd raises ZeroDivisionError and the bare `except` above retries it
        # forever, hanging the job rather than failing it.
        #   1e-290 keeps 1.0/psi <= 1e290, i.e. 18 orders below float64 max, and is
        # deliberately NOT PRScsx_mt's EFF_PSI_FLOOR = 1e-20. The two constants are
        # not comparable: 1e-20 sits in the extreme tail of the MT product
        # psi_pp*psi_t but in the bulk of psi here. Measured 2026-11-10 at n_snp=2000,
        # n_iter=5000: with a 1e-20 clamp active ~2.1% of SNPs are clamped per
        # iteration (MT's own floor: 0.73%), and unclamped 40-47% of psi values sit
        # below 1e-20. On two boundary-check replicates it moved PRS-CSx corr_pred by
        # -0.0019 overall and -0.0031 in EAS (95% CI [-0.0045, -0.0017], 27/32 cells
        # negative, p = 3e-4) while leaving PRS-CSx-MT bit-identical -- i.e. it is a
        # statistical intervention that handicaps the baseline in MT's favour, not a
        # numerical guard.
        #   At 1e-290 it is a guard and nothing else. Measured activity: 0 firings in
        # the npop_p1 a=0.01 arms, and 13-19 firings over 5000 iterations (never more
        # than one SNP at a time) at a=0.005 -- exactly the runaway events that
        # otherwise kill the job. It never fires with two or more populations: min psi
        # over 5000 iterations is 1.7e-199 at a=0.005 and 1.2e-195 to 3.0e-235 at
        # a=0.002, 74 to 110 orders above the clamp. The 48 multi-population scenarios
        # and the committed a-grid boundary check are therefore bit-identical with and
        # without it. At a=1 psi never goes below 1.8e-09, so the untuned arm -- and
        # comparability with the v2 sweep and PRSxtra -- is untouched.
        psi[psi<1e-290] = 1e-290

        if phi_updt == True:
            w = random.gamma(1.0, 1.0/(phi+1.0))
            phi = random.gamma(p_tot*b+0.5, 1.0/(sum(delta)+w))

        # posterior
        if (itr > n_burnin) and (itr % thin == 0):
            for pp in range(n_pop):
                beta_est[pp] = beta_est[pp] + beta[pp]/n_pst
                beta_sq_est[pp] = beta_sq_est[pp] + beta[pp]**2/n_pst
                sigma_est[pp] = sigma_est[pp] + sigma[pp]/n_pst

            psi_est = psi_est + psi/n_pst
            phi_est = phi_est + phi/n_pst

            if (write_pst == 'TRUE') and (meta == 'TRUE'):
                for pp in range(n_pop):
                    beta_pst[pp][:,[qq]] = beta[pp]
                qq += 1

    # convert standardized beta to per-allele beta
    for pp in range(n_pop):
        beta_est[pp] /= het[pp]
        beta_sq_est[pp] /= het[pp]**2

    if (write_pst == 'TRUE') and (meta == 'TRUE'):
        for pp in range(n_pop):
            beta_pst[pp] /= het[pp]

    # meta
    if meta == 'TRUE':
        vv = np.zeros((p_tot,1))
        zz = np.zeros((p_tot,1))
        for pp in range(n_pop):
            vv[idx_dict[pp]] += 1.0/(beta_sq_est[pp]-beta_est[pp]**2)
            zz[idx_dict[pp]] += 1.0/(beta_sq_est[pp]-beta_est[pp]**2)*beta_est[pp]
        mu = zz/vv

        if write_pst == 'TRUE':
            vv = np.zeros((p_tot,1))
            zz = np.zeros((p_tot,n_pst))
            for pp in range(n_pop):
                vv[idx_dict[pp]] += 1.0/(beta_sq_est[pp]-beta_est[pp]**2)
                zz[idx_dict[pp],:] += 1.0/(beta_sq_est[pp]-beta_est[pp]**2)*beta_pst[pp]
            mu_pst = zz/vv    

    # write posterior effect sizes
    for pp in range(n_pop):
        if phi_updt == True:
            eff_file = out_dir + '/' + '%s_%s_pst_eff_a%d_b%.1f_phiauto_chr%d.txt' % (out_name, pop[pp], a, b, chrom)
        else:
            eff_file = out_dir + '/' + '%s_%s_pst_eff_a%d_b%.1f_phi%1.0e_chr%d.txt' % (out_name, pop[pp], a, b, phi, chrom)

        snp_pp = [snp_dict['SNP'][ii] for ii in idx_dict[pp]]
        bp_pp = [snp_dict['BP'][ii] for ii in idx_dict[pp]]
        a1_pp = [snp_dict['A1'][ii] for ii in idx_dict[pp]]
        a2_pp = [snp_dict['A2'][ii] for ii in idx_dict[pp]]

        with open(eff_file, 'w') as ff:
            for snp, bp, a1, a2, beta in zip(snp_pp, bp_pp, a1_pp, a2_pp, beta_est[pp]):
                ff.write('%d\t%s\t%d\t%s\t%s\t%.6e\n' % (chrom, snp, bp, a1, a2, beta.item()))

    if meta == 'TRUE':
        if phi_updt == True:
            eff_file = out_dir + '/' + '%s_META_pst_eff_a%d_b%.1f_phiauto_chr%d.txt' % (out_name, a, b, chrom)
        else:
            eff_file = out_dir + '/' + '%s_META_pst_eff_a%d_b%.1f_phi%1.0e_chr%d.txt' % (out_name, a, b, phi, chrom)

        with open(eff_file, 'w') as ff:
            if write_pst == 'TRUE':
                for snp, bp, a1, a2, beta in zip(snp_dict['SNP'], snp_dict['BP'], snp_dict['A1'], snp_dict['A2'], mu_pst):
                    ff.write(('%d\t%s\t%d\t%s\t%s' + '\t%.6e'*n_pst + '\n') % (chrom, snp, bp, a1, a2, *beta))
            else:
                for snp, bp, a1, a2, beta in zip(snp_dict['SNP'], snp_dict['BP'], snp_dict['A1'], snp_dict['A2'], mu):
                    ff.write('%d\t%s\t%d\t%s\t%s\t%.6e\n' % (chrom, snp, bp, a1, a2, beta.item()))


    # print estimated phi
    if phi_updt == True:
        print('... Estimated global shrinkage parameter: %1.2e ...' % np.float64(phi_est).item())

    print('... Done ...')


