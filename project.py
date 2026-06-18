import os
import sys
import numpy
import matplotlib
matplotlib.use('Agg')  # non-interactive backend, saves to file without display
import matplotlib.pyplot as plt

# -- make modules importable regardless of cwd --
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'modules'))

import pca          as PCA
import lda          as LDA
import gaussian_models as GM
import bayes_risk   as BR
import log_reg      as LR
import svm          as SVM
import gmm          as GMM

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
DATA_DIR    = os.path.join(os.path.dirname(__file__), 'data')
PLOTS_DIR   = os.path.join(os.path.dirname(__file__), 'results', 'plots')
TABLES_DIR  = os.path.join(os.path.dirname(__file__), 'results', 'tables')

os.makedirs(PLOTS_DIR,  exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

# ─────────────────────────────────────────────
#  TARGET APPLICATION
# ─────────────────────────────────────────────
PT  = 0.1   # effective prior for class 1
CFN = 1.0
CFP = 1.0

# ─────────────────────────────────────────────
#  UTILITIES
# ─────────────────────────────────────────────
def vcol(x):
    return x.reshape((x.size, 1))

def vrow(x):
    return x.reshape((1, x.size))

def load_project_data(fname):
    """Load trainData.txt / evalData.txt.
    Format: 'f1 , f2 , ... , f6 , label' (space-comma-space separated).
    Returns (D, L) with D as (6 x N) column-vector matrix and L as 1-D int array.
    """
    DList, LList = [], []
    with open(fname) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',')]
            attrs = numpy.array([float(p) for p in parts[:-1]])
            label = int(parts[-1])
            DList.append(vcol(attrs))
            LList.append(label)
    D = numpy.hstack(DList)
    L = numpy.array(LList, dtype=numpy.int32)
    return D, L

def split_db_2to1(D, L, seed=0):
    """Split dataset 2/3 training, 1/3 validation (same as all labs)."""
    nTrain = int(D.shape[1] * 2.0 / 3.0)
    numpy.random.seed(seed)
    idx = numpy.random.permutation(D.shape[1])
    idxTrain = idx[:nTrain]
    idxTest  = idx[nTrain:]
    return (D[:, idxTrain], L[idxTrain]), (D[:, idxTest], L[idxTest])

def bayes_error_plot(S, L, label, color, ax, left=-3, right=3, npts=21):
    """Plot actDCF and minDCF curves vs log-odds on a given axes."""
    effPriorLogOdds = numpy.linspace(left, right, npts)
    effPriors = 1.0 / (1.0 + numpy.exp(-effPriorLogOdds))
    actDCF, minDCF = [], []
    for ep in effPriors:
        actDCF.append(BR.compute_actDCF_binary_fast(S, L, ep, 1.0, 1.0))
        minDCF.append(BR.compute_minDCF_binary_fast(S, L, ep, 1.0, 1.0))
    ax.plot(effPriorLogOdds, minDCF, color=color, linestyle='--', label=label + ' minDCF')
    ax.plot(effPriorLogOdds, actDCF, color=color, linestyle='-',  label=label + ' actDCF')
    return effPriorLogOdds, actDCF, minDCF

def save_table(filename, lines):
    """Write a list of strings to a table file in results/tables/."""
    path = os.path.join(TABLES_DIR, filename)
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('  [saved] %s' % path)

def section_header(title):
    print()
    print('=' * 60)
    print('  ' + title)
    print('=' * 60)

# ─────────────────────────────────────────────
#  SECTION 0 — DATA LOADING
# ─────────────────────────────────────────────
def section0_load_data():
    section_header('SECTION 0 — Data Loading')
    D_train, L_train = load_project_data(os.path.join(DATA_DIR, 'trainData.txt'))
    D_eval,  L_eval  = load_project_data(os.path.join(DATA_DIR, 'evalData.txt'))

    (DTR, LTR), (DVAL, LVAL) = split_db_2to1(D_train, L_train)
    DTE, LTE = D_eval, L_eval

    print('  Train total : %d samples, %d features' % (D_train.shape[1], D_train.shape[0]))
    print('  DTR         : %d samples  (class 0: %d, class 1: %d)' % (DTR.shape[1],  (LTR==0).sum(),  (LTR==1).sum()))
    print('  DVAL        : %d samples  (class 0: %d, class 1: %d)' % (DVAL.shape[1], (LVAL==0).sum(), (LVAL==1).sum()))
    print('  DTE (eval)  : %d samples  (class 0: %d, class 1: %d)' % (DTE.shape[1],  (LTE==0).sum(),  (LTE==1).sum()))

    return DTR, LTR, DVAL, LVAL, DTE, LTE

# ─────────────────────────────────────────────
#  SECTION 1 — EXPLORATORY ANALYSIS
# ─────────────────────────────────────────────
def section1_exploratory(DTR, LTR):
    section_header('SECTION 1 — Exploratory Analysis')

    nFeatures = DTR.shape[0]
    D0 = DTR[:, LTR == 0]
    D1 = DTR[:, LTR == 1]

    # Histograms
    for f in range(nFeatures):
        fig, ax = plt.subplots()
        ax.hist(D0[f, :], bins=40, density=True, alpha=0.5, color='C0', label='Class 0')
        ax.hist(D1[f, :], bins=40, density=True, alpha=0.5, color='C1', label='Class 1')
        ax.set_xlabel('Feature %d' % f)
        ax.set_ylabel('Density')
        ax.set_title('Feature %d distribution' % f)
        ax.legend()
        fig.tight_layout()
        path = os.path.join(PLOTS_DIR, 'hist_feat_%d.pdf' % f)
        fig.savefig(path)
        plt.close(fig)

    # Scatter plots (all pairs)
    for f1 in range(nFeatures):
        for f2 in range(f1 + 1, nFeatures):
            fig, ax = plt.subplots()
            ax.scatter(D0[f1, :], D0[f2, :], s=2, color='C0', alpha=0.4, label='Class 0')
            ax.scatter(D1[f1, :], D1[f2, :], s=2, color='C1', alpha=0.4, label='Class 1')
            ax.set_xlabel('Feature %d' % f1)
            ax.set_ylabel('Feature %d' % f2)
            ax.set_title('Scatter f%d vs f%d' % (f1, f2))
            ax.legend()
            fig.tight_layout()
            path = os.path.join(PLOTS_DIR, 'scatter_%d_%d.pdf' % (f1, f2))
            fig.savefig(path)
            plt.close(fig)

    print('  Histograms and scatter plots saved to results/plots/')

# ─────────────────────────────────────────────
#  SECTION 2 — PCA & LDA
# ─────────────────────────────────────────────
def section2_pca_lda(DTR, LTR, DVAL, LVAL):
    section_header('SECTION 2 — PCA analysis + LDA classifier baseline')

    nFeatures = DTR.shape[0]

    # --- PCA: explained variance ---
    mu = vcol(DTR.mean(1))
    C  = ((DTR - mu) @ (DTR - mu).T) / DTR.shape[1]
    _, s, _ = numpy.linalg.svd(C)
    explained = numpy.cumsum(s) / s.sum()

    fig, ax = plt.subplots()
    ax.plot(range(1, nFeatures + 1), explained, marker='o')
    ax.set_xlabel('Number of PCA components')
    ax.set_ylabel('Cumulative explained variance')
    ax.set_title('PCA — Explained Variance')
    ax.set_xticks(range(1, nFeatures + 1))
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'pca_variance.pdf'))
    plt.close(fig)

    print('  PCA explained variance (cumulative):')
    for i, v in enumerate(explained):
        print('    %d components: %.1f%%' % (i+1, v*100))

    # --- LDA classifier (no PCA) ---
    ULDA = LDA.compute_lda_JointDiag(DTR, LTR, m=1)
    DTR_lda  = LDA.apply_lda(ULDA, DTR)
    DVAL_lda = LDA.apply_lda(ULDA, DVAL)

    # Orient so that class 1 has higher mean projection
    if DTR_lda[0, LTR==1].mean() < DTR_lda[0, LTR==0].mean():
        ULDA     = -ULDA
        DTR_lda  = LDA.apply_lda(ULDA, DTR)
        DVAL_lda = LDA.apply_lda(ULDA, DVAL)

    SVAL_lda = DVAL_lda.ravel()
    minDCF_lda = BR.compute_minDCF_binary_fast(SVAL_lda, LVAL, PT, CFN, CFP)
    actDCF_lda = BR.compute_actDCF_binary_fast(SVAL_lda, LVAL, PT, CFN, CFP)
    print()
    print('  LDA classifier (no PCA):')
    print('    minDCF (pT=%.1f): %.4f' % (PT, minDCF_lda))
    print('    actDCF (pT=%.1f): %.4f' % (PT, actDCF_lda))

    # --- LDA with PCA preprocessing: find best m ---
    print()
    print('  LDA with PCA preprocessing (sweeping m):')
    lda_pca_results = []
    for m in range(1, nFeatures + 1):
        UPCA     = PCA.compute_pca(DTR, m)
        DTR_pca  = PCA.apply_pca(UPCA, DTR)
        DVAL_pca = PCA.apply_pca(UPCA, DVAL)
        ULDA_m   = LDA.compute_lda_JointDiag(DTR_pca, LTR, m=1)
        Dtr_l    = LDA.apply_lda(ULDA_m, DTR_pca)
        Dval_l   = LDA.apply_lda(ULDA_m, DVAL_pca)
        if Dtr_l[0, LTR==1].mean() < Dtr_l[0, LTR==0].mean():
            ULDA_m = -ULDA_m
            Dval_l = LDA.apply_lda(ULDA_m, DVAL_pca)
        S = Dval_l.ravel()
        mDCF = BR.compute_minDCF_binary_fast(S, LVAL, PT, CFN, CFP)
        aDCF = BR.compute_actDCF_binary_fast(S, LVAL, PT, CFN, CFP)
        lda_pca_results.append((m, mDCF, aDCF))
        print('    PCA m=%d -> minDCF=%.4f  actDCF=%.4f' % (m, mDCF, aDCF))

    best_m = min(lda_pca_results, key=lambda x: x[1])
    print('  [BEST PCA+LDA] m=%d -> minDCF=%.4f' % (best_m[0], best_m[1]))

    lines = ['LDA Results', '=' * 40,
             'No PCA:',
             '  minDCF (pT=%.1f): %.4f' % (PT, minDCF_lda),
             '  actDCF (pT=%.1f): %.4f' % (PT, actDCF_lda),
             '',
             'PCA preprocessing:',
             '  m   minDCF   actDCF']
    for m, md, ad in lda_pca_results:
        lines.append('  %d   %.4f   %.4f' % (m, md, ad))
    lines.append('')
    lines.append('Best: m=%d, minDCF=%.4f' % (best_m[0], best_m[1]))
    save_table('lda_results.txt', lines)

    return SVAL_lda   # baseline scores for Bayes error plot

# ─────────────────────────────────────────────
#  SECTION 3 — MVG, TIED MVG, NAIVE BAYES
# ─────────────────────────────────────────────
def section3_gaussian_models(DTR, LTR, DVAL, LVAL):
    section_header('SECTION 3 — MVG / Tied MVG / Naive Bayes')

    configs = [
        ('MVG',        GM.Gau_MVG_ML_estimates),
        ('Tied MVG',   GM.Gau_Tied_ML_estimates),
        ('Naive Bayes',GM.Gau_Naive_ML_estimates),
    ]

    results = {}
    lines = ['Gaussian Models Results (pT=%.1f)' % PT, '=' * 50,
             '  %-12s  minDCF    actDCF' % 'Model']

    for name, estimator in configs:
        hParams = estimator(DTR, LTR)
        llr = GM.logpdf_GAU_ND(DVAL, hParams[1][0], hParams[1][1]) \
            - GM.logpdf_GAU_ND(DVAL, hParams[0][0], hParams[0][1])
        mDCF = BR.compute_minDCF_binary_fast(llr, LVAL, PT, CFN, CFP)
        aDCF = BR.compute_actDCF_binary_fast(llr, LVAL, PT, CFN, CFP)
        results[name] = (llr, mDCF, aDCF)
        line = '  %-12s  %.4f    %.4f' % (name, mDCF, aDCF)
        lines.append(line)
        print(line)

    # Bayes error plot
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['C0', 'C1', 'C2']
    for (name, (llr, _, _)), col in zip(results.items(), colors):
        bayes_error_plot(llr, LVAL, name, col, ax)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel('log-odds')
    ax.set_ylabel('DCF')
    ax.set_title('Bayes Error Plot — Gaussian Models')
    ax.legend(fontsize=7)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'bayes_error_gaussian.pdf'))
    plt.close(fig)

    save_table('gaussian_models.txt', lines)
    return results

# ─────────────────────────────────────────────
#  SECTION 4 — LOGISTIC REGRESSION
# ─────────────────────────────────────────────
def section4_logistic_regression(DTR, LTR, DVAL, LVAL):
    section_header('SECTION 4 — Logistic Regression')

    lambdas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    pEmp    = (LTR == 1).sum() / LTR.size   # empirical prior for LLR correction

    results = {}
    lines   = ['Logistic Regression Results (pT=%.1f)' % PT, '=' * 60]

    # ── Linear LR ──
    print('  Linear LR:')
    lines.append('\nLinear LR')
    lines.append('  lambda      minDCF    actDCF')
    lin_minDCF = []
    for l in lambdas:
        w, b  = LR.trainLogRegBinary(DTR, LTR, l)
        sVal  = (vrow(w) @ DTR + b).ravel() - numpy.log(pEmp / (1 - pEmp))
        sVAL  = (vrow(w) @ DVAL + b).ravel() - numpy.log(pEmp / (1 - pEmp))
        mDCF  = BR.compute_minDCF_binary_fast(sVAL, LVAL, PT, CFN, CFP)
        aDCF  = BR.compute_actDCF_binary_fast(sVAL, LVAL, PT, CFN, CFP)
        lin_minDCF.append(mDCF)
        line  = '  %.0e       %.4f    %.4f' % (l, mDCF, aDCF)
        lines.append(line); print('  ' + line)
        results[('lin', l)] = (sVAL, mDCF, aDCF)

    best_lin = lambdas[numpy.argmin(lin_minDCF)]
    print('  [BEST linear] lambda=%.0e, minDCF=%.4f' % (best_lin, min(lin_minDCF)))

    # ── Quadratic LR ──
    DTR_exp  = LR.quadratic_feature_expansion(DTR)
    DVAL_exp = LR.quadratic_feature_expansion(DVAL)
    pEmp_exp = pEmp   # same empirical prior
    print()
    print('  Quadratic LR:')
    lines.append('\nQuadratic LR')
    lines.append('  lambda      minDCF    actDCF')
    quad_minDCF = []
    for l in lambdas:
        w, b  = LR.trainLogRegBinary(DTR_exp, LTR, l)
        sVAL  = (vrow(w) @ DVAL_exp + b).ravel() - numpy.log(pEmp_exp / (1 - pEmp_exp))
        mDCF  = BR.compute_minDCF_binary_fast(sVAL, LVAL, PT, CFN, CFP)
        aDCF  = BR.compute_actDCF_binary_fast(sVAL, LVAL, PT, CFN, CFP)
        quad_minDCF.append(mDCF)
        line  = '  %.0e       %.4f    %.4f' % (l, mDCF, aDCF)
        lines.append(line); print('  ' + line)
        results[('quad', l)] = (sVAL, mDCF, aDCF)

    best_quad = lambdas[numpy.argmin(quad_minDCF)]
    print('  [BEST quadratic] lambda=%.0e, minDCF=%.4f' % (best_quad, min(quad_minDCF)))

    # ── Prior-weighted LR (pT=0.1) ──
    print()
    print('  Prior-weighted LR (pT=%.1f):' % PT)
    lines.append('\nPrior-weighted LR (pT=%.1f)' % PT)
    lines.append('  lambda      minDCF    actDCF')
    pw_minDCF = []
    for l in lambdas:
        w, b  = LR.trainWeightedLogRegBinary(DTR, LTR, l, PT)
        sVAL  = (vrow(w) @ DVAL + b).ravel() - numpy.log(PT / (1 - PT))
        mDCF  = BR.compute_minDCF_binary_fast(sVAL, LVAL, PT, CFN, CFP)
        aDCF  = BR.compute_actDCF_binary_fast(sVAL, LVAL, PT, CFN, CFP)
        pw_minDCF.append(mDCF)
        line  = '  %.0e       %.4f    %.4f' % (l, mDCF, aDCF)
        lines.append(line); print('  ' + line)
        results[('pw', l)] = (sVAL, mDCF, aDCF)

    best_pw = lambdas[numpy.argmin(pw_minDCF)]
    print('  [BEST prior-weighted] lambda=%.0e, minDCF=%.4f' % (best_pw, min(pw_minDCF)))

    # ── Plots ──
    fig, ax = plt.subplots()
    ax.plot(numpy.log10(lambdas), lin_minDCF,  marker='o', label='Linear LR')
    ax.plot(numpy.log10(lambdas), quad_minDCF, marker='s', label='Quadratic LR')
    ax.plot(numpy.log10(lambdas), pw_minDCF,   marker='^', label='Prior-weighted LR')
    ax.set_xlabel('log10(lambda)')
    ax.set_ylabel('minDCF')
    ax.set_title('LR — minDCF vs lambda (pT=%.1f)' % PT)
    ax.legend(); ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'lr_minDCF.pdf'))
    plt.close(fig)

    save_table('logistic_regression.txt', lines)
    return results

# ─────────────────────────────────────────────
#  SECTION 5 — SVM
# ─────────────────────────────────────────────
def section5_svm(DTR, LTR, DVAL, LVAL):
    section_header('SECTION 5 — Support Vector Machines')

    # Note: train_dual_SVM_linear uses factr=numpy.nan (exact convergence, as in Lab 8).
    # Large C values may require more iterations on this dataset.
    # The grid below covers a representative range while keeping runtime tractable.
    C_values = [1e-2, 1e-1, 1.0]
    results  = {}
    lines    = ['SVM Results (pT=%.1f)' % PT, '=' * 60]

    # ── Linear SVM ──
    print('  Linear SVM (K=1):')
    lines.append('\nLinear SVM (K=1)')
    lines.append('  C           minDCF    actDCF')
    lin_minDCF = []
    for C in C_values:
        w, b  = SVM.train_dual_SVM_linear(DTR, LTR, C, K=1)
        sVAL  = (vrow(w) @ DVAL + b).ravel()
        mDCF  = BR.compute_minDCF_binary_fast(sVAL, LVAL, PT, CFN, CFP)
        aDCF  = BR.compute_actDCF_binary_fast(sVAL, LVAL, PT, CFN, CFP)
        lin_minDCF.append(mDCF)
        line  = '  %.0e       %.4f    %.4f' % (C, mDCF, aDCF)
        lines.append(line); print('  ' + line)
        results[('lin', C)] = (sVAL, mDCF, aDCF)

    best_lin_C = C_values[numpy.argmin(lin_minDCF)]
    print('  [BEST linear SVM] C=%.0e, minDCF=%.4f' % (best_lin_C, min(lin_minDCF)))

    # ── RBF SVM — reduced grid (3x3) for tractable runtime ──
    gamma_values = [1e-2, 0.1, 1.0]
    C_rbf        = [1e-1, 1.0, 10.0]
    print()
    print('  RBF SVM:')
    lines.append('\nRBF SVM')
    lines.append('  C           gamma       minDCF    actDCF')
    rbf_grid = numpy.zeros((len(C_rbf), len(gamma_values)))
    for ci, C in enumerate(C_rbf):
        for gi, gamma in enumerate(gamma_values):
            fScore = SVM.train_dual_SVM_kernel(DTR, LTR, C, SVM.rbfKernel(gamma), eps=1.0)
            sVAL   = fScore(DVAL)
            mDCF   = BR.compute_minDCF_binary_fast(sVAL, LVAL, PT, CFN, CFP)
            aDCF   = BR.compute_actDCF_binary_fast(sVAL, LVAL, PT, CFN, CFP)
            rbf_grid[ci, gi] = mDCF
            line   = '  %.0e       %.0e        %.4f    %.4f' % (C, gamma, mDCF, aDCF)
            lines.append(line); print('  ' + line)
            results[('rbf', C, gamma)] = (sVAL, mDCF, aDCF)

    best_rbf_idx = numpy.unravel_index(numpy.argmin(rbf_grid), rbf_grid.shape)
    best_rbf_C   = C_rbf[best_rbf_idx[0]]
    best_rbf_g   = gamma_values[best_rbf_idx[1]]
    print('  [BEST RBF SVM] C=%.0e, gamma=%.0e, minDCF=%.4f' % (best_rbf_C, best_rbf_g, rbf_grid.min()))

    # ── Polynomial SVM (degree 2) ──
    C_poly = [1e-2, 1e-1, 1.0]
    print()
    print('  Polynomial SVM (degree=2, c=1):')
    lines.append('\nPolynomial SVM (degree=2, c=1)')
    lines.append('  C           minDCF    actDCF')
    poly_minDCF = []
    for C in C_poly:
        fScore = SVM.train_dual_SVM_kernel(DTR, LTR, C, SVM.polyKernel(2, 1), eps=1.0)
        sVAL   = fScore(DVAL)
        mDCF   = BR.compute_minDCF_binary_fast(sVAL, LVAL, PT, CFN, CFP)
        aDCF   = BR.compute_actDCF_binary_fast(sVAL, LVAL, PT, CFN, CFP)
        poly_minDCF.append(mDCF)
        line   = '  %.0e       %.4f    %.4f' % (C, mDCF, aDCF)
        lines.append(line); print('  ' + line)
        results[('poly', C)] = (sVAL, mDCF, aDCF)

    best_poly_C = C_poly[numpy.argmin(poly_minDCF)]
    print('  [BEST poly SVM] C=%.0e, minDCF=%.4f' % (best_poly_C, min(poly_minDCF)))

    # ── Plots ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(numpy.log10(C_values),  lin_minDCF,  marker='o', label='Linear')
    axes[0].plot(numpy.log10(C_poly),    poly_minDCF, marker='s', label='Poly (d=2,c=1)')
    axes[0].set_xlabel('log10(C)'); axes[0].set_ylabel('minDCF')
    axes[0].set_title('SVM linear & poly — minDCF vs C')
    axes[0].legend(); axes[0].grid(True)

    im = axes[1].imshow(rbf_grid, aspect='auto', origin='lower')
    axes[1].set_xticks(range(len(gamma_values)))
    axes[1].set_xticklabels(['%.0e' % g for g in gamma_values])
    axes[1].set_yticks(range(len(C_rbf)))
    axes[1].set_yticklabels(['%.0e' % c for c in C_rbf])
    axes[1].set_xlabel('gamma'); axes[1].set_ylabel('C')
    axes[1].set_title('SVM RBF — minDCF heatmap')
    fig.colorbar(im, ax=axes[1])

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'svm_results.pdf'))
    plt.close(fig)

    save_table('svm_results.txt', lines)
    return results

# ─────────────────────────────────────────────
#  SECTION 6 — GMM
# ─────────────────────────────────────────────
def section6_gmm(DTR, LTR, DVAL, LVAL):
    section_header('SECTION 6 — Gaussian Mixture Models')

    covTypes   = ['full', 'diagonal', 'tied']
    numCompList = [1, 2, 4, 8, 16]
    PSI_EIG    = 0.01

    results = {}
    lines   = ['GMM Results (pT=%.1f)' % PT, '=' * 60,
               '  %-10s  comp   minDCF    actDCF' % 'CovType']

    fig, ax = plt.subplots(figsize=(8, 5))
    colors  = {'full': 'C0', 'diagonal': 'C1', 'tied': 'C2'}

    for covType in covTypes:
        minDCF_list = []
        print('  %s:' % covType)
        for numC in numCompList:
            gmm0 = GMM.train_GMM_LBG_EM(DTR[:, LTR==0], numC, covType=covType, psiEig=PSI_EIG, verbose=False)
            gmm1 = GMM.train_GMM_LBG_EM(DTR[:, LTR==1], numC, covType=covType, psiEig=PSI_EIG, verbose=False)
            llr  = GMM.logpdf_GMM(DVAL, gmm1) - GMM.logpdf_GMM(DVAL, gmm0)
            mDCF = BR.compute_minDCF_binary_fast(llr, LVAL, PT, CFN, CFP)
            aDCF = BR.compute_actDCF_binary_fast(llr, LVAL, PT, CFN, CFP)
            minDCF_list.append(mDCF)
            line = '  %-10s  %-4d   %.4f    %.4f' % (covType, numC, mDCF, aDCF)
            lines.append(line); print('  ' + line)
            results[(covType, numC)] = (llr, mDCF, aDCF)

        ax.plot(range(len(numCompList)), minDCF_list, marker='o',
                color=colors[covType], label=covType)

    ax.set_xticks(range(len(numCompList)))
    ax.set_xticklabels([str(n) for n in numCompList])
    ax.set_xlabel('Number of components')
    ax.set_ylabel('minDCF')
    ax.set_title('GMM — minDCF vs components (pT=%.1f)' % PT)
    ax.legend(); ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'gmm_minDCF.pdf'))
    plt.close(fig)

    # Best per covType
    print()
    for covType in covTypes:
        best = min([(numC, results[(covType, numC)][1]) for numC in numCompList], key=lambda x: x[1])
        print('  [BEST %s] numC=%d, minDCF=%.4f' % (covType, best[0], best[1]))

    save_table('gmm_results.txt', lines)
    return results

# ─────────────────────────────────────────────
#  SECTION 7 — CALIBRATION
# ─────────────────────────────────────────────
def section7_calibration(DVAL, LVAL, candidate_scores):
    """candidate_scores: dict {label: (S_DVAL, minDCF, actDCF)}"""
    section_header('SECTION 7 — Score Calibration')

    lines = ['Calibration Results (pT=%.1f)' % PT, '=' * 60,
             '  %-22s  minDCF    actDCF(pre)  actDCF(cal)' % 'System']

    # Single-fold: take every 3rd score for calibration training, rest for validation
    fig, ax = plt.subplots(figsize=(10, 6))
    colors  = ['C0', 'C1', 'C2', 'C3', 'C4']
    calibrated_scores = {}   # label -> calibrated DVAL scores

    for (label, (S, mDCF_orig, aDCF_orig)), col in zip(candidate_scores.items(), colors):
        SCAL = S[::3]
        SVAL = numpy.hstack([S[1::3], S[2::3]])
        LCAL = LVAL[::3]
        LVAL_cal = numpy.hstack([LVAL[1::3], LVAL[2::3]])

        w, b   = LR.trainWeightedLogRegBinary(vrow(SCAL), LCAL, 0, PT)
        S_cal  = (w.T @ vrow(SVAL) + b - numpy.log(PT / (1 - PT))).ravel()

        mDCF_cal = BR.compute_minDCF_binary_fast(S_cal, LVAL_cal, PT, CFN, CFP)
        aDCF_cal = BR.compute_actDCF_binary_fast(S_cal, LVAL_cal, PT, CFN, CFP)
        aDCF_pre = BR.compute_actDCF_binary_fast(SVAL,  LVAL_cal, PT, CFN, CFP)

        line = '  %-22s  %.4f    %.4f       %.4f' % (label, mDCF_cal, aDCF_pre, aDCF_cal)
        lines.append(line); print(line)

        bayes_error_plot(SVAL,  LVAL_cal, label + ' (pre)',  col, ax)
        bayes_error_plot(S_cal, LVAL_cal, label + ' (cal)',  col, ax)

        # Store full-DVAL calibrated scores (retrain on full calibration set for later use)
        w_full, b_full = LR.trainWeightedLogRegBinary(vrow(S), LVAL, 0, PT)
        calibrated_scores[label] = (w_full, b_full, S)   # keep model + raw scores

    ax.set_ylim(0, 1.0)
    ax.set_xlabel('log-odds'); ax.set_ylabel('DCF')
    ax.set_title('Bayes Error Plot — Calibration')
    ax.legend(fontsize=6); ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'bayes_error_calibration.pdf'))
    plt.close(fig)

    save_table('calibration_results.txt', lines)
    return calibrated_scores

# ─────────────────────────────────────────────
#  SECTION 8 — FUSION & FINAL EVALUATION
# ─────────────────────────────────────────────
def section8_fusion_eval(DTR, LTR, DVAL, LVAL, DTE, LTE, calibrated_scores, candidate_scores):
    section_header('SECTION 8 — Fusion & Final Evaluation on Eval Set')

    # ── Re-score all candidate systems on DTE ──
    # candidate_scores is  {label: (S_DVAL, minDCF, actDCF)}
    # We need to retrain each model on DTR and score DTE.
    # For GMM and SVM the scorer is already embedded; here we retrieve the best
    # individual models' DTE scores that were passed in.

    lines = ['Final Evaluation Results (pT=%.1f)' % PT, '=' * 60]

    # --- Single-fold calibration on DVAL scores, apply to DTE scores ---
    # The caller passes dte_scores dict alongside candidate_scores
    # Convention: candidate_scores[label] = (S_DVAL, S_DTE, mDCF, aDCF)

    SCAL_list, LCAL = [], None
    SVAL_list        = []
    LVAL_cal         = None

    labels_order = list(candidate_scores.keys())

    for label in labels_order:
        S_DVAL, S_DTE, _, _ = candidate_scores[label]
        SCAL_i  = S_DVAL[::3]
        SVAL_i  = numpy.hstack([S_DVAL[1::3], S_DVAL[2::3]])
        SCAL_list.append(SCAL_i)
        SVAL_list.append(SVAL_i)
        if LCAL is None:
            LCAL     = LVAL[::3]
            LVAL_cal = numpy.hstack([LVAL[1::3], LVAL[2::3]])

    fig, ax = plt.subplots(figsize=(10, 6))
    colors  = ['C0', 'C1', 'C2', 'C3', 'C4']

    # Individual calibrated systems on DTE
    eval_lines = ['Individual systems on eval set:',
                  '  %-22s  minDCF    actDCF' % 'System']
    for (label, (S_DVAL, S_DTE, _, _)), col in zip(candidate_scores.items(), colors):
        SCAL = S_DVAL[::3]
        LCAL_i = LVAL[::3]
        w, b = LR.trainWeightedLogRegBinary(vrow(SCAL), LCAL_i, 0, PT)
        S_DTE_cal = (w.T @ vrow(S_DTE) + b - numpy.log(PT / (1 - PT))).ravel()
        mDCF = BR.compute_minDCF_binary_fast(S_DTE_cal, LTE, PT, CFN, CFP)
        aDCF = BR.compute_actDCF_binary_fast(S_DTE_cal, LTE, PT, CFN, CFP)
        line = '  %-22s  %.4f    %.4f' % (label, mDCF, aDCF)
        eval_lines.append(line); print(line)
        bayes_error_plot(S_DTE_cal, LTE, label, col, ax)

    # Fusion
    if len(labels_order) >= 2:
        SCAL_mat = numpy.vstack(SCAL_list)
        SVAL_mat = numpy.vstack(SVAL_list)
        DTE_mat  = numpy.vstack([candidate_scores[l][1][::1] for l in labels_order])
        # align DTE scores
        DTE_mat_stack = numpy.vstack([candidate_scores[l][1] for l in labels_order])

        w_fus, b_fus = LR.trainWeightedLogRegBinary(SCAL_mat, LCAL, 0, PT)
        S_fus_val    = (w_fus.T @ SVAL_mat + b_fus - numpy.log(PT / (1 - PT))).ravel()
        S_fus_dte    = (w_fus.T @ DTE_mat_stack + b_fus - numpy.log(PT / (1 - PT))).ravel()

        mDCF_fus_val = BR.compute_minDCF_binary_fast(S_fus_val, LVAL_cal, PT, CFN, CFP)
        aDCF_fus_val = BR.compute_actDCF_binary_fast(S_fus_val, LVAL_cal, PT, CFN, CFP)
        mDCF_fus_dte = BR.compute_minDCF_binary_fast(S_fus_dte, LTE, PT, CFN, CFP)
        aDCF_fus_dte = BR.compute_actDCF_binary_fast(S_fus_dte, LTE, PT, CFN, CFP)

        eval_lines.append('')
        eval_lines.append('Fusion (val):  minDCF=%.4f  actDCF=%.4f' % (mDCF_fus_val, aDCF_fus_val))
        eval_lines.append('Fusion (eval): minDCF=%.4f  actDCF=%.4f' % (mDCF_fus_dte, aDCF_fus_dte))
        print('  [Fusion] val  minDCF=%.4f  actDCF=%.4f' % (mDCF_fus_val, aDCF_fus_val))
        print('  [Fusion] eval minDCF=%.4f  actDCF=%.4f' % (mDCF_fus_dte, aDCF_fus_dte))

        bayes_error_plot(S_fus_dte, LTE, 'Fusion', 'black', ax)

    ax.set_ylim(0, 1.0)
    ax.set_xlabel('log-odds'); ax.set_ylabel('DCF')
    ax.set_title('Bayes Error Plot — Final Evaluation')
    ax.legend(fontsize=6); ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'bayes_error_final.pdf'))
    plt.close(fig)

    lines += eval_lines
    save_table('final_results.txt', lines)

# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    # ── 0. Load ──
    DTR, LTR, DVAL, LVAL, DTE, LTE = section0_load_data()

    # ── 1. Exploratory ──
    section1_exploratory(DTR, LTR)

    # ── 2. PCA + LDA baseline ──
    section2_pca_lda(DTR, LTR, DVAL, LVAL)

    # ── 3. Gaussian models — collect best scores ──
    gau_results = section3_gaussian_models(DTR, LTR, DVAL, LVAL)
    # gau_results: {'MVG': (llr_DVAL, mDCF, aDCF), ...}

    # ── 4. Logistic Regression — collect best scores ──
    lr_results = section4_logistic_regression(DTR, LTR, DVAL, LVAL)
    # lr_results: {('lin', lambda): (sVAL, mDCF, aDCF), ...}

    # ── 5. SVM — collect best scores ──
    svm_results = section5_svm(DTR, LTR, DVAL, LVAL)

    # ── 6. GMM — collect best scores ──
    gmm_results = section6_gmm(DTR, LTR, DVAL, LVAL)

    # ── Select best system per family (by minDCF on DVAL) ──
    # -- Best Gaussian --
    best_gau_name = min(gau_results, key=lambda k: gau_results[k][1])
    best_gau_score_dval = gau_results[best_gau_name][0]

    # -- Best LR --
    best_lr_key   = min(lr_results, key=lambda k: lr_results[k][1])
    best_lr_score_dval = lr_results[best_lr_key][0]
    best_lr_name  = 'LR-%s-%.0e' % best_lr_key

    # -- Best SVM --
    best_svm_key  = min(svm_results, key=lambda k: svm_results[k][1])
    best_svm_score_dval = svm_results[best_svm_key][0]
    best_svm_name = 'SVM-' + '-'.join(['%.0e' % v if isinstance(v, float) else str(v) for v in best_svm_key])

    # -- Best GMM --
    best_gmm_key  = min(gmm_results, key=lambda k: gmm_results[k][1])
    best_gmm_score_dval = gmm_results[best_gmm_key][0]
    best_gmm_name = 'GMM-%s-%d' % best_gmm_key

    section_header('BEST SYSTEMS SELECTED FOR CALIBRATION & FUSION')
    for name, (s, md, ad) in [
        (best_gau_name,   (best_gau_score_dval,  gau_results[best_gau_name][1],  gau_results[best_gau_name][2])),
        (best_lr_name,    (best_lr_score_dval,   lr_results[best_lr_key][1],   lr_results[best_lr_key][2])),
        (best_svm_name,   (best_svm_score_dval,  svm_results[best_svm_key][1],  svm_results[best_svm_key][2])),
        (best_gmm_name,   (best_gmm_score_dval,  gmm_results[best_gmm_key][1],  gmm_results[best_gmm_key][2])),
    ]:
        print('  %-25s  minDCF=%.4f  actDCF=%.4f' % (name, md, ad))

    # ── Re-score best systems on DTE (retrain on full DTR) ──
    section_header('Re-training best systems on full DTR for DTE scoring')

    pEmp = (LTR == 1).sum() / LTR.size

    # Best Gaussian on DTE
    hParams_gau = getattr(GM, {
        'MVG':         'Gau_MVG_ML_estimates',
        'Tied MVG':    'Gau_Tied_ML_estimates',
        'Naive Bayes': 'Gau_Naive_ML_estimates',
    }[best_gau_name])(DTR, LTR)
    best_gau_dte = GM.logpdf_GAU_ND(DTE, hParams_gau[1][0], hParams_gau[1][1]) \
                 - GM.logpdf_GAU_ND(DTE, hParams_gau[0][0], hParams_gau[0][1])

    # Best LR on DTE
    lr_type, lr_lambda = best_lr_key
    if lr_type == 'lin':
        w_lr, b_lr = LR.trainLogRegBinary(DTR, LTR, lr_lambda)
        best_lr_dte = (vrow(w_lr) @ DTE + b_lr).ravel() - numpy.log(pEmp / (1 - pEmp))
    elif lr_type == 'quad':
        DTR_exp = LR.quadratic_feature_expansion(DTR)
        DTE_exp = LR.quadratic_feature_expansion(DTE)
        w_lr, b_lr = LR.trainLogRegBinary(DTR_exp, LTR, lr_lambda)
        best_lr_dte = (vrow(w_lr) @ DTE_exp + b_lr).ravel() - numpy.log(pEmp / (1 - pEmp))
    else:  # pw
        w_lr, b_lr = LR.trainWeightedLogRegBinary(DTR, LTR, lr_lambda, PT)
        best_lr_dte = (vrow(w_lr) @ DTE + b_lr).ravel() - numpy.log(PT / (1 - PT))

    # Best SVM on DTE
    svm_type = best_svm_key[0]
    if svm_type == 'lin':
        C_svm = best_svm_key[1]
        w_svm, b_svm = SVM.train_dual_SVM_linear(DTR, LTR, C_svm, K=1)
        best_svm_dte = (vrow(w_svm) @ DTE + b_svm).ravel()
    elif svm_type == 'rbf':
        C_svm, g_svm = best_svm_key[1], best_svm_key[2]
        fScore = SVM.train_dual_SVM_kernel(DTR, LTR, C_svm, SVM.rbfKernel(g_svm), eps=1.0)
        best_svm_dte = fScore(DTE)
    else:  # poly
        C_svm = best_svm_key[1]
        fScore = SVM.train_dual_SVM_kernel(DTR, LTR, C_svm, SVM.polyKernel(2, 1), eps=1.0)
        best_svm_dte = fScore(DTE)

    # Best GMM on DTE
    gmm_covType, gmm_numC = best_gmm_key
    gmm0_full = GMM.train_GMM_LBG_EM(DTR[:, LTR==0], gmm_numC, covType=gmm_covType, psiEig=0.01, verbose=False)
    gmm1_full = GMM.train_GMM_LBG_EM(DTR[:, LTR==1], gmm_numC, covType=gmm_covType, psiEig=0.01, verbose=False)
    best_gmm_dte = GMM.logpdf_GMM(DTE, gmm1_full) - GMM.logpdf_GMM(DTE, gmm0_full)

    # ── 7. Calibration ──
    # candidate_scores for calibration: (S_DVAL, mDCF, aDCF)
    cal_candidates = {
        best_gau_name: (best_gau_score_dval, gau_results[best_gau_name][1], gau_results[best_gau_name][2]),
        best_lr_name:  (best_lr_score_dval,  lr_results[best_lr_key][1],    lr_results[best_lr_key][2]),
        best_svm_name: (best_svm_score_dval, svm_results[best_svm_key][1],  svm_results[best_svm_key][2]),
        best_gmm_name: (best_gmm_score_dval, gmm_results[best_gmm_key][1],  gmm_results[best_gmm_key][2]),
    }
    section7_calibration(DVAL, LVAL, cal_candidates)

    # ── 8. Fusion & final eval ──
    # candidate_scores for fusion: (S_DVAL, S_DTE, mDCF, aDCF)
    fusion_candidates = {
        best_gau_name: (best_gau_score_dval, best_gau_dte, gau_results[best_gau_name][1], gau_results[best_gau_name][2]),
        best_lr_name:  (best_lr_score_dval,  best_lr_dte,  lr_results[best_lr_key][1],    lr_results[best_lr_key][2]),
        best_svm_name: (best_svm_score_dval, best_svm_dte, svm_results[best_svm_key][1],  svm_results[best_svm_key][2]),
        best_gmm_name: (best_gmm_score_dval, best_gmm_dte, gmm_results[best_gmm_key][1],  gmm_results[best_gmm_key][2]),
    }
    calibrated_scores = {}  # placeholder (section7 returns internal model info)
    section8_fusion_eval(DTR, LTR, DVAL, LVAL, DTE, LTE, calibrated_scores, fusion_candidates)

    print()
    print('=' * 60)
    print('  DONE — results saved in results/plots/ and results/tables/')
    print('=' * 60)

if __name__ == '__main__':
    main()
