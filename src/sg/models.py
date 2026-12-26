import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy

from typing import Type

from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

from scipy.stats import zscore, sem

from core.data import (
    load_sess,
    get_strategy_filter_idxs,
    get_psths_ref,
    get_encoder_io,
    get_tavg_sc_cond,
    get_choice_ts,
    get_psths_cond,
)
from core.tv_consts import tv_vals

from core.viz import plot_raincloud

from squiggs.neuron_viewer import NeuronViewer
from squiggs.renderers import (
    FitRenderer,
    FitRendererTime,
    PETHWeightRenderer,
    PETHWeightRendererTime,
    PETHRasterRenderer,
)
from utils.paths import FIGURES_DIR
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import check_cv
from sklearn.utils.validation import check_is_fitted, validate_data


class LassoCV2D(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        alphas=None,
        *,
        n_alphas=20,
        fit_intercept=True,
        cv=None,
        max_iter=1000,
        tol=1e-4,
        n_jobs=None,
    ):
        self.alphas = alphas
        self.n_alphas = n_alphas
        self.fit_intercept = fit_intercept
        self.cv = cv
        self.max_iter = max_iter
        self.tol = tol
        self.n_jobs = n_jobs

    def _fit_target(self, X, y, splits):
        m = LassoCV(
            alphas=self.alphas,
            n_alphas=self.n_alphas,
            fit_intercept=self.fit_intercept,
            cv=splits,
            max_iter=self.max_iter,
            tol=self.tol,
            n_jobs=1,
        ).fit(X, y)
        return m.alpha_, m.intercept_, m.coef_, -m.mse_path_.mean(axis=1).min()

    def fit(self, X, Y):
        X, Y = validate_data(self, X, Y, multi_output=True, y_numeric=True)
        y_1d = Y.ndim == 1
        Y = Y.reshape(len(Y), -1)

        # materialize the splits once so every target sees identical folds
        splits = list(check_cv(self.cv).split(X))

        res = Parallel(n_jobs=self.n_jobs)(
            delayed(self._fit_target)(X, Y[:, j], splits) for j in range(Y.shape[1])
        )
        alpha, intercept, coef, score = map(np.array, zip(*res))

        if y_1d:  # match RidgeCV's shapes for a 1D y
            alpha, intercept, coef, score = alpha[0], intercept[0], coef[0], score[0]

        self.alpha_ = alpha  # (n_targets,)
        self.intercept_ = intercept  # (n_targets,)
        self.coef_ = coef  # (n_targets, n_features)
        self.best_score_ = score  # (n_targets,)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return X @ self.coef_.T + self.intercept_


class Encoder:
    def __init__(
        self,
        subj_id: str = None,
        sess_id: str = None,
        **kwargs,
    ):
        self.subj_id = subj_id
        self.sess_id = sess_id

        self.num_bins = None

        self.random_state = kwargs.pop("random_state", 1024)

        self.tv_keys = kwargs.pop(
            "tv_keys",
            [
                "response",
                "rewarded",
                "response_prev",
                "rewarded_prev",
            ],
        )

        self.response_prev_only = kwargs.pop("response_prev_only", True)

        self.strategy_params = kwargs.pop("strategy_params", None)
        self.add_interaction = kwargs.pop("add_interaction", False)
        self.interaction_regrs = kwargs.pop("interaction_regrs", None)
        self.add_svd = kwargs.pop("add_svd", False)
        if self.add_svd:
            self.num_svd = kwargs.pop("num_svd", 10)
        self.add_licks = kwargs.pop("add_licks", False)
        self.do_ohe = kwargs.pop("do_ohe", False)

        self.lasso = kwargs.pop("lasso", False)

        self.n = kwargs.pop("n", None)
        self.full_trial = kwargs.pop("full_trial", False)

        self.norm = kwargs.pop("norm", True)
        self.max_reg = kwargs.pop("max_reg", 5)

        self.num_tents = kwargs.pop("num_tents", 5)

        self.tpre = kwargs.pop("tpre", 0.5)
        self.tpost = kwargs.pop("tpost", 1)
        self.alignment = kwargs.pop("alignment", "choice")
        self.edge_inclusive = kwargs.pop("edge_inclusive", True)

        self.tpre_ref = kwargs.pop("tpre_ref", 0.5)
        self.tpost_ref = kwargs.pop("tpost_ref", 1)
        self.alignment_ref = kwargs.pop("alignment_ref", "choice")

        self.binwidth_ms = kwargs.pop("binwidth_ms", 25)
        self.thresh = kwargs.pop("thresh", 1)

        self.forbid_data_access = kwargs.pop("forbid_data_access", False)

        if len(kwargs) > 0:
            extra_kwargs = ", ".join('"%s' % k for k in list(kwargs.keys()))
            raise ValueError("Extra arguments %s" % extra_kwargs)

    def seed(self):
        np.random.seed(self.random_state)

    def get_data(self, svd_stepsize=None):
        if self.forbid_data_access:
            raise AttributeError("tried to get data when forbidden")

        def _edge_inclusive(t):
            return t + 0.001 if self.edge_inclusive else t

        (
            self.spike_times,
            self.trial_data,
            self.psths,
            self.session_data,
            self.regions,
            self.tbin_edges,
        ) = load_sess(
            subj_id=self.subj_id,
            sess_id=self.sess_id,
            tpre=_edge_inclusive(self.tpre),
            tpost=_edge_inclusive(self.tpost),
            alignment=self.alignment,
            tpre_ref=_edge_inclusive(self.tpre_ref),
            tpost_ref=_edge_inclusive(self.tpost_ref),
            alignment_ref=self.alignment_ref,
            binwidth_ms=self.binwidth_ms,
            response_prev_only=self.response_prev_only,
            add_svd=self.add_svd,
            add_licks=self.add_licks,
            svd_stepsize=svd_stepsize,
            full_trial=self.full_trial,
            thresh=self.thresh,
        )

        self.tbin_centers = (self.tbin_edges - (self.binwidth_ms / (2 * 1000)))[1:]
        if self.n is not None:
            self.idxs = np.sort(
                np.random.choice(len(self.trial_data), self.n, replace=False)
            )
            self.trial_data = self.trial_data.iloc[self.idxs]
            self.psths = {reg: self.psths[reg][:, self.idxs, :] for reg in self.regions}

    def build_dm(self):
        if self.forbid_data_access:
            raise AttributeError("tried to build dm when forbidden")

        if not (hasattr(self, "psths")):
            self.get_data()
        (
            self.tents,
            self.tvs,
            self.robs,
            self.tv_names,
            self.tv_idxs,
            self.reg_idxs,
        ) = get_encoder_io(
            self.psths,
            self.trial_data,
            self.regions,
            norm=self.norm,
            num_tents=self.num_tents,
            tv_keys=self.tv_keys,
            num_bins=self.num_bins,
            strategy_params=self.strategy_params,
            add_interaction=self.add_interaction,
            interaction_regrs=self.interaction_regrs,
            add_svd=self.add_svd,
            num_svd=self.num_svd if self.add_svd else None,
            add_licks=self.add_licks,
            binwidth_ms=self.binwidth_ms,
            do_ohe=self.do_ohe,
        )

        self.num_trials, self.num_tv = self.tvs.shape
        self.num_units = self.robs.shape[-1]

    def fit_baseline(self, robs=None):
        if not (hasattr(self, "tents") and (hasattr(self, "robs") or robs is not None)):
            self.build_dm()

        robs = self.robs if robs is None else robs

        self.baseline_model = RidgeCV(
            alphas=np.logspace(
                -self.max_reg, self.max_reg, 2 * self.max_reg + 1, base=10
            ),
            alpha_per_target=True,
        ).fit(self.tents, robs)

        self.baseline_weights = self.baseline_model.coef_

    def baseline_predict(self, robs=None):
        if not hasattr(self, "robs_predict"):
            self.robs_predict = {}

        if not hasattr(self, "baseline_model"):
            self.fit_baseline(robs=robs)

        self.robs_predict["baseline"] = self.baseline_model.predict(self.tents)

    def fit_encoder(self, baseline_robs=None):
        if not (hasattr(self, "robs")):
            self.build_dm()

        if (
            not hasattr(self, "robs_predict")
            or "baseline" not in self.robs_predict.keys()
        ):
            self.baseline_predict(robs=baseline_robs)

        if self.lasso:
            self.encoder = LassoCV2D(n_jobs=-1, cv=3, tol=1e-3).fit(
                self.tvs, self.robs - self.robs_predict["baseline"]
            )
        else:
            self.encoder = RidgeCV(
                alphas=np.logspace(
                    -self.max_reg, self.max_reg, 2 * self.max_reg + 1, base=10
                ),
                alpha_per_target=True,
            ).fit(self.tvs, self.robs - self.robs_predict["baseline"])

        self.encoder_weights = self.encoder.coef_

    def encoder_predict(self, baseline_robs=None):
        if (
            not hasattr(self, "robs_predict")
            or "baseline" not in self.robs_predict.keys()
        ):
            self.baseline_predict(robs=baseline_robs)

        if not hasattr(self, "encoder"):
            self.fit_encoder()

        self.robs_predict["encoder"] = self.robs_predict[
            "baseline"
        ] + self.encoder.predict(self.tvs)

    def _get_predictions(self, is_encoder, **kwargs):
        if is_encoder:
            return self._get_predictions_encoder(**kwargs)
        else:
            return self._get_predictions_baseline(**kwargs)

    def _get_predictions_baseline(self, idxs, io, model=None):
        train_idxs, test_idxs = idxs
        dm, robs = io

        if model is None:
            if self.lasso:
                model = LassoCV2D(n_jobs=-1, cv=3, tol=1e-3).fit(
                    dm[train_idxs], robs[train_idxs]
                )
            else:
                model = RidgeCV(
                    alphas=np.logspace(
                        -self.max_reg, self.max_reg, 2 * self.max_reg + 1, base=10
                    ),
                    alpha_per_target=True,
                ).fit(dm[train_idxs], robs[train_idxs])
        return model.predict(dm[test_idxs]), model

    def _get_predictions_encoder(
        self, idxs, io, baseline_model=None, baseline_predict=None
    ):
        train_idxs, test_idxs = idxs
        if baseline_predict is not None:
            tvs, robs = io
        else:
            tents, tvs, robs = io

        if baseline_predict is None:
            baseline_predict = baseline_model.predict(tents)

        if self.lasso:
            encoder = LassoCV2D(n_jobs=-1, cv=3, tol=1e-3).fit(
                tvs[train_idxs],
                robs[train_idxs] - baseline_predict[train_idxs],
            )

        else:
            ridge_kw = dict(
                alphas=np.logspace(
                    -self.max_reg, self.max_reg, 2 * self.max_reg + 1, base=10
                ),
                alpha_per_target=True,
            )
            X_tr = tvs[train_idxs]
            Y_tr = robs[train_idxs] - baseline_predict[train_idxs]
            try:
                encoder = RidgeCV(**ridge_kw).fit(X_tr, Y_tr)
            except np.linalg.LinAlgError:
                encoder = RidgeCV(gcv_mode="eigen", **ridge_kw).fit(X_tr, Y_tr)

        return baseline_predict[test_idxs] + encoder.predict(tvs[test_idxs]), encoder

    def get_r2(self, n_folds=20, p_train=0.8):
        if not hasattr(self, "robs"):
            self.build_dm()
        self.yhats = {
            k: np.zeros((self.num_trials, self.num_units))
            for k in ["baseline", "encoder"]
        }

        for i, (train_idxs, test_idxs) in enumerate(
            KFold(n_splits=n_folds, shuffle=True, random_state=0).split(self.robs)
        ):
            # train, test, save test predictions
            self.yhats["baseline"][test_idxs], baseline_model = self._get_predictions(
                is_encoder=False,
                io=(self.tents, self.robs),
                idxs=(train_idxs, test_idxs),
            )

            self.yhats["encoder"][test_idxs], _ = self._get_predictions(
                is_encoder=True,
                io=(self.tents, self.tvs, self.robs),
                idxs=(train_idxs, test_idxs),
                baseline_model=baseline_model,
            )

        self.scores = {
            k: r2_score(self.robs, yhat, multioutput="raw_values", force_finite=False)
            for k, yhat in self.yhats.items()
        }

    def get_weights(self, regr, val=None):
        if val is not None:
            return self.encoder_weights[:, self.tv_idxs[f"{regr}_{val}"]]
        else:
            if regr in self.tv_keys:
                idxs = [self.tv_idxs[f"{regr}_{val}"] for val in tv_vals[regr]]
            elif regr == "tents":
                idxs = [self.tv_idxs[f"{regr}_{val}"] for val in range(self.num_tents)]
            return self.encoder_weights[:, idxs]

    def get_xtion_key(self, regr_a, regr_b):
        if f"{regr_a}_{regr_b}" in self.tv_idxs.keys():
            return f"{regr_a}_{regr_b}"
        else:
            return f"{regr_b}_{regr_a}"

    def verify(self, r2_comp=True, subtract_baseline=True):
        ncols = 3 if self.tv_keys is not None else 2
        _, axes = plt.subplots(
            ncols=ncols, nrows=1, figsize=(ncols * 1.5, 1.5), tight_layout=True
        )

        # baseline vs encoder r2
        if r2_comp:
            self.plot_r2_comp(ax=axes[0])
        else:
            self.plot_r2_distro(ax=axes[0])

        # p(resp)
        # self.plot_p_resp(axes[1]) FLAG: out of service for now
        # from core.viz import plot_kdes

        # scores_no_ps = deepcopy(self.scores)
        # if "ps_baseline" in scores_no_ps.keys():
        #     scores_no_ps.pop("ps_baseline")
        # plot_kdes(scores_no_ps, label=r"$r^2$", ax=axes[1])

        # sctavg vs beta weight
        if self.tv_keys is not None:
            self.plot_sctavg_weights(
                axes[1], regr="response", subtract_baseline=subtract_baseline
            )
            self.plot_sctavg_weights(
                axes[2], regr="rewarded", subtract_baseline=subtract_baseline
            )

    def plot_r2_distro(self, ax=None, **kwargs):
        if not hasattr(self, "scores"):
            self.get_r2()

        if ax is None:
            _, ax = plt.subplots(tight_layout=True)

        plot_raincloud(self.scores["encoder"], label=r"$r^2$, encoder", ax=ax, **kwargs)

    def plot_r2_comp(self, reg=None, ax=None):
        if not hasattr(self, "scores"):
            try:
                self.get_r2()
            except NotImplementedError:
                return

        if ax is None:
            _, ax = plt.subplots(tight_layout=True)

        if reg is None:
            ax.scatter(
                self.scores["baseline"], self.scores["encoder"], s=0.5, alpha=0.5
            )
        else:
            ax.scatter(
                self.scores["baseline"][self.reg_idxs[reg]],
                self.scores["encoder"][self.reg_idxs[reg]],
                s=0.5,
                alpha=0.5,
            )
        ax.plot([-0.5, 1], [-0.5, 1], color="#666666", linestyle="--", linewidth=0.5)
        ax.plot([-0.5, 1], [-0.5, 1], color="#666666", linestyle="--", linewidth=0.5)
        ax.axhline(y=0, color="k", linewidth=0.5)
        ax.axvline(x=0, color="k", linewidth=0.5)

        ax.set_xlabel(r"$r^2$, drift")
        ax.set_ylabel(r"$r^2$, encoder")
        return ax

    def get_sctavg_weights(
        self, regr="response", baseline_robs=None, subtract_baseline=True
    ):
        if regr not in ["response", "rewarded"]:
            raise NotImplementedError(f"regr={regr} is not currently supported.")
        if not hasattr(self, "encoder"):
            self.fit_encoder()

        if not hasattr(self, "sc_tavg"):
            self.sc_tavg = {}

        if regr in self.sc_tavg.keys():
            return
        if subtract_baseline:
            # get baseline explained variance
            if (
                not hasattr(self, "robs_predict")
                or "baseline" not in self.robs_predict.keys()
            ):
                self.baseline_predict(robs=baseline_robs)
            robs_baseline = self.robs_predict["baseline"]
            self.robs_baseline = robs_baseline

            # get tv explained variance (besides pivot)
            pivot_idx = self.tv_idxs[regr]
            self.tv_pivot_ko = deepcopy(self.tvs)
            self.tv_pivot_ko[:, pivot_idx] = 0

            robs_tv = self.encoder.predict(self.tv_pivot_ko)
            self.robs_to_subtract = robs_baseline + robs_tv

        else:
            # robs_to_subtract = None
            pass

        a = get_tavg_sc_cond(
            self.robs,
            self.trial_data,
            regr=regr,
            robs_to_subtract=self.robs_to_subtract,
            subtract_robs=subtract_baseline,
        )
        self.sc_tavg[regr] = a

    def plot_sctavg_weights(self, ax, regr="response", subtract_baseline=True):
        if not hasattr(self, "sc_tavg") or regr not in self.sc_tavg.keys():
            self.get_sctavg_weights(regr=regr, subtract_baseline=subtract_baseline)
        if ax is None:
            fig, ax = plt.subplots(figsize=(2, 2), tight_layout=True)

        if regr == "response":
            p_pos = (self.trial_data.response == 1).mean()
            p_neg = (self.trial_data.response == -1).mean()

            robs_resid_pos = self.sc_tavg[regr]["left"]
            robs_resid_neg = self.sc_tavg[regr]["right"]
        elif regr == "rewarded":
            p_pos = (self.trial_data.rewarded == 1).mean()
            p_neg = (self.trial_data.rewarded == 0).mean()

            robs_resid_pos = self.sc_tavg[regr]["corr"]
            robs_resid_neg = self.sc_tavg[regr]["incorr"]

        robs_bweights = p_pos * robs_resid_pos - p_neg * robs_resid_neg  # / 2

        ax.scatter(
            robs_bweights,
            self.encoder_weights[:, self.tv_idxs[regr]],
            s=0.5,
            alpha=0.5,
            vmin=1e-5,
            vmax=1e5,
            c=self.encoder.alpha_,
            cmap="viridis",
            norm="log",
        )

        mn = min(min(robs_bweights), min(self.encoder_weights[:, self.tv_idxs[regr]]))
        mx = max(max(robs_bweights), max(self.encoder_weights[:, self.tv_idxs[regr]]))
        ax.plot(
            [1.05 * mn, 1.05 * mx],
            [1.05 * mn, 1.05 * mx],
            color="#666666",
            linewidth=0.7,
            linestyle="--",
            zorder=0,
        )
        ax.axhline(y=0, color="k", linewidth=0.5)
        ax.axvline(x=0, color="k", linewidth=0.5)

        ax.set_xlabel(f"resid spk count, {regr}")
        ax.set_ylabel(f"beta weight, {regr}")

    def get_resp_units(self):
        if not hasattr(self, "scores"):
            self.get_r2()

        self.resp_idxs = np.where(
            (self.scores["encoder"] > self.scores["baseline"])
            & (self.scores["encoder"] > 0)
        )[0]
        self.p_resp = len(self.resp_idxs) / self.num_units

    def plot_p_resp(self, ax):
        if ax is None:
            _, ax = plt.figure(tight_layout=True)

        if not hasattr(self, "resp_idxs"):
            self.get_resp_units()

        ax.pie(
            [self.num_units - len(self.resp_idxs), len(self.resp_idxs)],
            colors=["#666666", "#F1AeAe"],
            autopct="%.1f%%",
            startangle=90,
        )

    def view_fits(self, reg="DLS", model="encoder", baseline_robs=None):
        if reg not in self.regions:
            raise ValueError(f"{reg} must be in {self.regions}")

        if not hasattr(self, "robs_predict") or model not in self.robs_predict.keys():
            if model == "encoder":
                self.encoder_predict()
            elif model == "baseline":
                self.baseline_predict(robs=baseline_robs)
            else:
                raise ValueError(
                    f"valid arguments for model are 'encoder' and 'baseline,' not {model}"
                )

        if not hasattr(self, "scores"):
            self.get_r2()

        if self.norm:
            y = self.robs[:, self.reg_idxs[reg]]
            yhat = self.robs_predict[model][:, self.reg_idxs[reg]]
        else:
            y = (self.robs[:, self.reg_idxs[reg]] * (1000 / self.binwidth_ms),)
            yhat = self.robs_predict[model][:, self.reg_idxs[reg]]
            (*(1000 / self.binwidth_ms),)

        r = FitRenderer(
            y=y,
            yhat=yhat,
            ylabel="Spike Count (norm)" if self.norm else "Firing Rate (sp/s)",
            rsquared=self.scores[model][self.reg_idxs[reg]],
            mode="lite",
        )

        return NeuronViewer(
            num_units=self.psths[reg].shape[0], render_func=r, fig_dir=FIGURES_DIR
        )

    def view_weights(self, reg="DLS", mode="response"):
        if reg not in self.regions:
            raise ValueError(f"{reg} must be in {self.regions}")

        if not hasattr(self, "encoder"):
            self.fit_encoder()

        # sc_tavg = get_tavg_sc_cond(
        #     self.robs[:, self.reg_idxs[reg]], self.trial_data, regr=mode
        # )

        r = PETHWeightRenderer(
            weights=self.encoder_weights[self.reg_idxs[reg], :],
            weight_names=self.tv_idxs.keys(),
            robs=self.robs[:, self.reg_idxs[reg]],
            robs_ylabel="Spike Count",
            # sc_tavg=sc_tavg,
            event_times=get_choice_ts(self.trial_data, mode=mode),
            spike_times=self.spike_times[reg],
            peths=get_psths_cond(self.psths[reg], self.trial_data, mode=mode),
            pres=self.tpre,
            posts=self.tpost,
            binwidth_s=self.binwidth_ms / 1000,
            tbin_centers=self.tbin_centers,
        )

        return NeuronViewer(
            num_units=self.psths[reg].shape[0], render_func=r, fig_dir=FIGURES_DIR
        )

    def view_peths(
        self,
        reg="DLS",
        mode="response",
    ):
        if reg not in self.regions:
            raise ValueError(f"{reg} must be in {self.regions}")

        if not hasattr(self, "psths"):
            self.get_data()

        r = PETHRasterRenderer(
            event_times=get_choice_ts(self.trial_data, mode=mode),
            spike_times=self.spike_times[reg],
            peths=get_psths_cond(self.psths[reg], self.trial_data, mode=mode),
            pres=self.tpre,
            posts=self.tpost,
            binwidth_s=self.binwidth_ms / 1000,
            tbin_centers=self.tbin_centers,
            s=0.5,
            linewidths=0.5,
        )

        return NeuronViewer(
            num_units=self.reg_idxs[reg].shape[0], render_func=r, fig_dir=FIGURES_DIR
        )


class SharedGain(Encoder):
    def __init__(self, subj_id, sess_id, n_latents, **kwargs):
        self.subj_id = subj_id
        self.sess_id = sess_id

        self.n_latents = n_latents
        super().__init__(subj_id, sess_id, **kwargs)


class StrategyEncoder(Encoder):
    def __init__(
        self,
        subj_id,
        sess_id,
        strategy_filter,
        **kwargs,
    ):
        self.subj_id = subj_id
        self.sess_id = sess_id

        self.strategy_filter = strategy_filter
        self.replace = kwargs.pop("replace", False)
        self.balance_strategy = kwargs.pop("balance_strategy", True)
        if self.balance_strategy:
            self.cond_balance = kwargs.pop("cond_balance", False)
        self.min_num_trials = kwargs.pop("min_num_trials", 40)

        self.idxs = kwargs.pop("idxs", None)

        if not (self.strategy_filter == "mb" or self.strategy_filter == "mf"):
            raise ValueError("strategy_filter must be mb or mf")

        # relevant for build dm and fit baseline
        self.encoder_ref = Encoder(subj_id=subj_id, sess_id=sess_id, **kwargs)

        super().__init__(
            subj_id,
            sess_id,
            num_tents=self.encoder_ref.num_tents,
            **kwargs,
        )

    def get_data(self, svd_stepsize=None):
        super().get_data(svd_stepsize=svd_stepsize)

        if self.idxs is None:
            self.idxs_all = get_strategy_filter_idxs(
                self.trial_data,
                self.strategy_filter,
                replace=self.replace,
                balance_strategy=self.balance_strategy,
                cond_balance=self.cond_balance if self.balance_strategy else False,
            )
            self.idxs = self.idxs_all[self.strategy_filter]
        if len(self.idxs) < self.min_num_trials:
            raise ValueError(
                f"# trials after balancing for trial count (len(self.idxs)) is less than {self.min_num_trials}"
            )

        self.trial_data = self.trial_data.iloc[self.idxs]
        self.psths = {reg: self.psths[reg][:, self.idxs, :] for reg in self.regions}

    def build_dm(self):
        super().build_dm()

        self.encoder_ref.build_dm()
        self.tents = self.encoder_ref.tents[self.idxs]

        if self.norm:
            # want to have normalized with respect to all the trials
            self.robs = self.encoder_ref.robs[self.idxs]

    def fit_baseline(self, robs=None):
        self.encoder_ref.fit_baseline(robs=robs)
        self.baseline_model = self.encoder_ref.baseline_model

    def get_r2(self, n_folds=20, p_train=0.8, baseline_robs=None):
        if not hasattr(self, "robs"):
            self.build_dm()
        if not hasattr(self, "baseline_model"):
            self.fit_baseline(robs=baseline_robs)

        yhats = {
            k: np.zeros((self.num_trials, self.num_units))
            for k in ["baseline", "encoder"]
        }

        for i, (train_idxs, test_idxs) in enumerate(
            KFold(n_splits=n_folds, shuffle=True, random_state=0).split(self.robs)
        ):
            yhats["encoder"][test_idxs], _ = self._get_predictions(
                is_encoder=True,
                io=(self.tents, self.tvs, self.robs),
                idxs=(train_idxs, test_idxs),
                baseline_model=self.baseline_model,
            )

        yhats["baseline"] = self.baseline_model.predict(self.tents)

        self.scores = {
            k: r2_score(self.robs, yhat, multioutput="raw_values", force_finite=False)
            for k, yhat in yhats.items()
        }

    def verify(self, subtract_baseline=True):
        super().verify(r2_comp=False)


class ShuffledEncoder:
    def __init__(
        self,
        subj_id,
        sess_id,
        enc_class: Type[Encoder] = Encoder,
        **kwargs,
    ):
        self.subj_id = subj_id
        self.sess_id = sess_id
        self.enc_class = enc_class

        self.kwargs = kwargs

        self.encoder_full = enc_class(subj_id, sess_id, **kwargs)
        self.encoder_full.get_r2()

        self.regressors = [
            k for k in self.encoder_full.tv_idxs.keys() if "tents" not in k
        ]

    def get_cvr2(self, pivot, n_iters=20):
        if pivot not in self.regressors and pivot is not None:
            raise ValueError(f"pivot {pivot} is not in {self.regressors}")
        if pivot is None:
            pivot = "nonsense"

        if not hasattr(self, "cvr2"):
            self.cvr2_unit = {}
            self.cvr2 = {}

        if not hasattr(self, "encoders_cvr2"):
            self.encoders_cvr2 = {}

        self.cvr2_unit[pivot] = np.zeros((n_iters, self.encoder_full.num_units))
        self.cvr2[pivot] = np.zeros((n_iters,))

        for i in range(n_iters):
            encoder_shuffle = self.enc_class(
                self.subj_id, self.sess_id, random_state=i, **self.kwargs
            )
            encoder_shuffle.build_dm()

            # shuffle all taskvars besides the pivot
            for tv in self.regressors:
                if not tv == pivot:
                    idx = encoder_shuffle.tv_idxs[tv]
                    encoder_shuffle.tvs[:, idx] = np.random.permutation(
                        encoder_shuffle.tvs[:, idx]
                    )

            encoder_shuffle.get_r2()

            # ...
            self.cvr2_unit[pivot][i] = encoder_shuffle.scores["encoder"]
            self.cvr2[pivot][i] = self.cvr2_unit[pivot][i].mean()

        self.encoders_cvr2[pivot] = encoder_shuffle

    def get_dr2(self, pivot, n_iters=20):
        if pivot not in self.regressors:
            raise ValueError(f"pivot {pivot} is not in {self.regressors}")

        if not hasattr(self, "dr2"):
            self.dr2_unit = {}
            self.dr2 = {}

        if not hasattr(self, "encoders_dr2"):
            self.encoders_dr2 = {}

        self.dr2_unit[pivot] = np.zeros((n_iters, self.encoder_full.num_units))
        self.dr2[pivot] = np.zeros((n_iters,))

        for i in range(n_iters):
            encoder_shuffle = self.enc_class(
                self.subj_id, self.sess_id, random_state=i, **self.kwargs
            )
            encoder_shuffle.build_dm()

            # shuffle the pivot
            idx = encoder_shuffle.tv_idxs[pivot]
            encoder_shuffle.tvs[:, idx] = np.random.permutation(
                encoder_shuffle.tvs[:, idx]
            )

            encoder_shuffle.get_r2()

            # ...
            self.dr2_unit[pivot][i] = (
                self.encoder_full.scores["encoder"] - encoder_shuffle.scores["encoder"]
            )
            self.dr2[pivot][i] = self.dr2_unit[pivot][i].mean()

        self.encoders_dr2[pivot] = encoder_shuffle

    def get_cvr2_all(self, n_iters=20):
        pivots = (
            self.regressors
            if not hasattr(self, "cvr2")
            else np.setdiff1d(self.regressors, list(self.cvr2.keys()))
        )
        for pivot in pivots:
            print(pivot)
            self.get_cvr2(pivot, n_iters=n_iters)

    def get_dr2_all(self, n_iters=20):
        pivots = (
            self.regressors
            if not hasattr(self, "dr2")
            else np.setdiff1d(self.regressors, list(self.dr2.keys()))
        )
        for pivot in pivots:
            print(pivot)
            self.get_dr2(pivot, n_iters=20)

    def get_cvr2_group(self, pivots, group, n_iters=20):
        for pivot in pivots:
            if pivot not in self.regressors:
                raise ValueError(f"{pivot} is not in {self.regressors}")

        if not hasattr(self, "cvr2"):
            self.cvr2_unit = {}
            self.cvr2 = {}

        if not hasattr(self, "encoders_cvr2"):
            self.encoders_cvr2 = {}

        self.cvr2_unit[group] = np.zeros((n_iters, self.encoder_full.num_units))
        self.cvr2[group] = np.zeros((n_iters,))

        for i in range(n_iters):
            encoder_shuffle = self.enc_class(
                self.subj_id, self.sess_id, random_state=i, **self.kwargs
            )
            encoder_shuffle.build_dm()

            # shuffle all taskvars besides the pivot
            for tv in self.regressors:
                if tv not in pivots:
                    idx = encoder_shuffle.tv_idxs[tv]
                    encoder_shuffle.tvs[:, idx] = np.random.permutation(
                        encoder_shuffle.tvs[:, idx]
                    )

            encoder_shuffle.get_r2()

            # ...
            self.cvr2_unit[group][i] = encoder_shuffle.scores["encoder"]
            self.cvr2[group][i] = self.cvr2_unit[group][i].mean()

        self.encoders_cvr2[group] = encoder_shuffle

    def get_dr2_group(self, pivots, group, n_iters=20):
        for pivot in pivots:
            if pivot not in self.regressors:
                raise ValueError(f"{pivot} is not in {self.regressors}")

        if not hasattr(self, "dr2"):
            self.dr2_unit = {}
            self.dr2 = {}

        if not hasattr(self, "encoders_dr2"):
            self.encoders_dr2 = {}

        self.dr2_unit[group] = np.zeros((n_iters, self.encoder_full.num_units))
        self.dr2[group] = np.zeros((n_iters,))

        for i in range(n_iters):
            encoder_shuffle = self.enc_class(
                self.subj_id, self.sess_id, random_state=i, **self.kwargs
            )
            encoder_shuffle.build_dm()

            # shuffle the pivot
            for pivot in pivots:
                idx = encoder_shuffle.tv_idxs[pivot]
                encoder_shuffle.tvs[:, idx] = np.random.permutation(
                    encoder_shuffle.tvs[:, idx]
                )

            encoder_shuffle.get_r2()

            # ...
            self.dr2_unit[group][i] = (
                self.encoder_full.scores["encoder"] - encoder_shuffle.scores["encoder"]
            )
            self.dr2[group][i] = self.dr2_unit[group][i].mean()

        self.encoders_dr2[group] = encoder_shuffle

    def get_cvr2_groups(self, pivots_groups, n_iters=20):
        for group, pivots in pivots_groups.items():
            print(f"{group}")
            self.get_cvr2_group(pivots, group, n_iters=n_iters)

    def get_dr2_groups(self, pivots_groups, n_iters=20):
        for group, pivots in pivots_groups.items():
            print(f"{group}")
            self.get_dr2_group(pivots, group, n_iters=n_iters)

    def plot_cvr2(self, mode="bar", add_full_r2=False):
        if (
            not hasattr(self, "cvr2")
            or len(np.setdiff1d(self.regressors, list(self.cvr2.keys()))) > 0
        ):
            self.get_cvr2_all()

        cvr2_mean = [self.cvr2[pivot].mean() for pivot in self.regressors]
        cvr2_std = [self.cvr2[pivot].std() for pivot in self.regressors]

        fig, ax = plt.subplots(figsize=(4, 3), tight_layout=True)

        if mode == "bar":
            ax.bar(self.regressors, cvr2_mean, width=0.5)
            ax.errorbar(
                x=self.regressors,
                y=cvr2_mean,
                yerr=cvr2_std,
                color="k",
                fmt=".",
                capsize=2,
            )

            if not hasattr(self.encoder_full, "scores"):
                self.encoder_full.get_r2()

            if add_full_r2:
                ax.axhline(
                    y=self.encoder_full.scores["encoder"].mean(),
                    color="#666666",
                    linewidth=0.5,
                    linestyle="--",
                    label=r"full $r^2$",
                )
                ax.legend(loc="upper right")
        elif mode == "boxplot":
            ax.boxplot(
                self.cvr2.values(),
                patch_artist=True,
                boxprops={"facecolor": "#40DAFCBB", "edgecolor": "k"},
                medianprops={"color": "k", "linewidth": 0.5},
                flierprops={
                    "marker": ".",
                    "markersize": 2,
                    "markerfacecolor": "#40DAFC",
                    "alpha": 0.6,
                },
            )
            ax.set_xticklabels(self.regressors, rotation=90)

        ax.set_ylabel(r"cv $r^2$")
        ax.tick_params(axis="x", labelrotation=90)

    def plot_dr2(self, mode="bar", add_full_r2=False):
        if (
            not hasattr(self, "dr2")
            or len(np.setdiff1d(self.regressors, list(self.dr2.keys()))) > 0
        ):
            self.get_dr2_all()

        dr2_mean = [self.dr2[pivot].mean() for pivot in self.regressors]
        dr2_std = [self.dr2[pivot].std() for pivot in self.regressors]

        fig, ax = plt.subplots(figsize=(4, 3), tight_layout=True)

        if mode == "bar":
            ax.bar(self.regressors, dr2_mean, width=0.5)
            ax.errorbar(
                x=self.regressors,
                y=dr2_mean,
                yerr=dr2_std,
                color="k",
                fmt=".",
                capsize=2,
            )

            if not hasattr(self.encoder_full, "scores"):
                self.encoder_full.get_r2()

            if add_full_r2:
                ax.axhline(
                    y=self.encoder_full.scores["encoder"].mean(),
                    color="#666666",
                    linewidth=0.5,
                    linestyle="--",
                    label=r"full $r^2$",
                )
                ax.legend(loc="upper right")
        elif mode == "barplot":
            ax.boxplot(
                self.dr2.values(),
                patch_artist=True,
                boxprops={"facecolor": "#40DAFCBB", "edgecolor": "k"},
                medianprops={"color": "k", "linewidth": 0.5},
                flierprops={
                    "marker": ".",
                    "markersize": 2,
                    "markerfacecolor": "#40DAFC",
                    "alpha": 0.6,
                },
            )
            ax.set_xticklabels(self.regressors, rotation=90)

        ax.set_ylabel(r"$\Delta r^2$")
        ax.tick_params(axis="x", labelrotation=90)

    def plot_bound_r2(self, ax=None):
        if (
            not hasattr(self, "cvr2")
            or len(np.setdiff1d(self.regressors, list(self.cvr2.keys()))) > 0
        ):
            self.get_cvr2_all()
        if (
            not hasattr(self, "dr2")
            or len(np.setdiff1d(self.regressors, list(self.dr2.keys()))) > 0
        ):
            self.get_dr2_all()

        if ax is None:
            _, ax = plt.subplots(tight_layout=True)

        n = len(self.regressors)
        x = np.arange(n)

        cvr2_mean = np.array([self.cvr2[pivot].mean() for pivot in self.regressors])
        cvr2_std = np.array([self.cvr2[pivot].std() for pivot in self.regressors])
        dr2_mean = np.array([self.dr2[pivot].mean() for pivot in self.regressors])
        dr2_std = np.array([self.dr2[pivot].std() for pivot in self.regressors])

        ax.errorbar(
            x=x,
            y=cvr2_mean,
            yerr=cvr2_std,
            fmt=".",
            color="#999999",
            markersize=1,
            capsize=2,
            label="maximal",
        )
        ax.errorbar(
            x=x,
            y=dr2_mean,
            yerr=dr2_std,
            fmt=".",
            color="#333333",
            markersize=1,
            capsize=2,
            label="unique",
        )

        if not hasattr(self.encoder_full, "scores"):
            self.encoder_full.get_r2()
        ax.axhline(
            y=self.encoder_full.scores["encoder"].mean(),
            color="#666666",
            linewidth=0.5,
            linestyle="--",
            label=r"full $r^2$",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(self.regressors)
        ax.tick_params(axis="x", labelrotation=90)
        ax.set_ylabel(r"$r^2$")

        ax.legend(loc="upper right")

        return ax


def make_tre(enc_class: Type[Encoder] = Encoder, tr_type="dme", **kwargs):
    if tr_type == "dme":
        return make_tre_dme(enc_class=enc_class, **kwargs)

    else:
        raise ValueError(f"valid val for tr_type is 'dme', not {tr_type}")


def make_tre_dme(enc_class: Type[Encoder] = Encoder, **kwargs):
    class TimeResolvedEncoder(enc_class):
        def __init__(
            self,
            subj_id,
            sess_id,
            stepsize_s=0.1,
            **kwargs,
        ):
            if not (isinstance(enc_class, type) and issubclass(enc_class, Encoder)):
                raise TypeError(
                    f"enc_class must be a subclass of Encoder, got {enc_class}"
                )

            self.subj_id = subj_id
            self.sess_id = sess_id

            self.tr_type = "design_matrix_expansion"

            self.stepsize_s = stepsize_s

            if self.stepsize_s < 0.001:
                raise ValueError("min stepsize is 1 ms")

            super().__init__(
                subj_id,
                sess_id,
                binwidth_ms=stepsize_s * 1000,
                forbid_data_access=True,
                **kwargs,
            )

            self.num_bins = int((self.tpre + self.tpost) / self.stepsize_s)

            if not self.num_bins * self.stepsize_s == self.tpre + self.tpost:
                raise ValueError(
                    f"stepsize {stepsize_s} s must evenly divide the spanned epoch [-{self.tpre}, {self.tpost}]"
                )

        def get_data(self):
            self.forbid_data_access = False
            super().get_data(svd_stepsize=self.stepsize_s)
            self.forbid_data_access = True

            self.epoch_keys = {
                i: self.tbin_edges[i : i + 2] for i in range(self.num_bins)
            }
            self.epoch_keys_str = [
                f"[{lo:g}, {hi:g}]" for lo, hi in self.epoch_keys.values()
            ]

        def build_dm(self):
            if not (hasattr(self, "psths")):
                self.get_data()
            (
                self.tents,
                self.tvs,
                _,
                self.tv_names,
                self.tv_idxs,
                self.reg_idxs,
            ) = get_encoder_io(
                self.psths,
                self.trial_data,
                self.regions,
                norm=self.norm,
                num_tents=self.num_tents,
                tv_keys=self.tv_keys,
                num_bins=self.num_bins,
                strategy_params=self.strategy_params,
                interaction_regrs=self.interaction_regrs,
                add_interaction=self.add_interaction,
                add_svd=self.add_svd,
                num_svd=self.num_svd if self.add_svd else None,
                add_licks=self.add_licks,
                binwidth_ms=self.binwidth_ms,
                do_ohe=self.do_ohe,
            )

            if enc_class is StrategyEncoder:
                self.encoder_ref.forbid_data_access = False
                self.encoder_ref.build_dm()
                self.encoder_ref.forbid_data_access = True
                self.tents = self.encoder_ref.tents[self.idxs]

            def _edge_inclusive(t):
                return t + 0.001 if self.edge_inclusive else t

            self.robs, _, self.t_tbin_edges = get_psths_ref(
                self.spike_times,
                self.encoder_ref.trial_data
                if enc_class is StrategyEncoder
                else self.trial_data,
                self.session_data,
                self.regions,
                tpre=_edge_inclusive(self.tpre),
                tpost=_edge_inclusive(self.tpost),
                binwidth_ms=self.stepsize_s * 1000,
                alignment=self.alignment,
                trial_start_pre=0,
                tpre_ref=_edge_inclusive(self.tpre_ref),
                tpost_ref=_edge_inclusive(self.tpost_ref),
                alignment_ref=self.alignment_ref,
                thresh=self.thresh,
            )

            self.robs = np.array(
                [unit for reg in self.regions for unit in self.robs[reg]]
            ).T

            if self.norm:
                self.robs = zscore(self.robs, axis=(0, 1))

            self.robs_tavg = self.robs.mean(axis=0)  # don't want to subsample robs_tavg

            if enc_class is StrategyEncoder:
                self.robs = self.robs[:, self.idxs, :]

            self.num_samples, self.num_tv = self.tvs.shape
            num_bins, self.num_trials, self.num_units = self.robs.shape

            self.robs = self.robs.transpose(1, 0, 2).reshape(-1, self.num_units)

            assert num_bins == self.num_bins

            if self.edge_inclusive:
                assert np.allclose(self.t_tbin_edges, self.tbin_edges), (
                    "alignment issue"
                )
            else:
                assert np.allclose(self.t_tbin_edges, self.tbin_edges[1:-1]), (
                    "alignment issue"
                )

            assert self.num_trials * self.num_bins == self.num_samples

        def fit_baseline(self, robs=None):
            if not hasattr(self, "robs_tavg"):
                self.build_dm()

            super().fit_baseline(robs=self.robs_tavg)

        def baseline_predict(self):
            if not hasattr(self, "robs_tavg"):
                self.build_dm()
            super().baseline_predict(robs=self.robs_tavg)

            self.robs_predict["baseline"] = np.repeat(
                self.robs_predict["baseline"], self.num_bins, axis=0
            )

        def fit_encoder(self):
            if (
                not hasattr(self, "robs_predict")
                or "baseline" not in self.robs_predict.keys()
            ):
                self.baseline_predict()

            super().fit_encoder(baseline_robs=self.robs_tavg)

        def encoder_predict(self):
            super().encoder_predict(baseline_robs=self.robs_tavg)

        def get_r2(self, n_folds=20, p_train=0.8):
            if (
                not hasattr(self, "robs_predict")
                or "baseline" not in self.robs_predict.keys()
            ):
                self.baseline_predict()

            self.yhats = {
                k: np.zeros((self.num_samples, self.num_units))
                for k in ["baseline", "encoder"]
            }

            for i, (train_idxs, test_idxs) in enumerate(
                KFold(n_splits=n_folds, shuffle=True, random_state=0).split(self.robs)
            ):
                # train, test, save test predictions
                self.yhats["encoder"][test_idxs], _ = self._get_predictions(
                    is_encoder=True,
                    io=(self.tvs, self.robs),
                    idxs=(train_idxs, test_idxs),
                    baseline_predict=self.robs_predict["baseline"],
                )

            self.baseline_predict()
            self.yhats["baseline"] = self.robs_predict["baseline"]

            self.scores = {
                k: r2_score(
                    self.robs, yhat, multioutput="raw_values", force_finite=False
                )
                for k, yhat in self.yhats.items()
            }

        def verify(self):
            if enc_class is StrategyEncoder:
                super().verify()
            elif enc_class is Encoder:
                super().verify(r2_comp=False)

        def get_sctavg_weights(
            self, regr="response", baseline_robs=None, subtract_baseline=True
        ):
            if regr not in ["response", "rewarded"]:
                raise NotImplementedError(f"regr={regr} is not currently supported.")
            if not hasattr(self, "encoder"):
                self.fit_encoder()

            if not hasattr(self, "sc_tavg"):
                self.sc_tavg = {}

            if regr in self.sc_tavg.keys():
                return

            self.sc_tavg[regr] = {k: [] for k in tv_vals[regr]}

            robs_3d = self.robs.reshape(
                self.num_trials, self.num_bins, self.num_units
            ).transpose(1, 0, 2)

            for i in range(self.num_bins):
                # get baseline explained variance
                if (
                    not hasattr(self, "robs_predict")
                    or "baseline" not in self.robs_predict.keys()
                ):
                    self.baseline_predict(robs=baseline_robs)
                robs_baseline = self.robs_predict["baseline"]
                self.robs_baseline = robs_baseline

                # get tv explained variance (besides pivot)
                pivot_idx = self.tv_idxs[f"{regr}_{i}"]
                self.tv_pivot_ko = deepcopy(self.tvs)
                self.tv_pivot_ko[:, pivot_idx] = 0

                robs_tv = self.encoder.predict(self.tv_pivot_ko)
                self.robs_to_subtract = robs_baseline + robs_tv

                robs_to_subtract_3d = self.robs_to_subtract.reshape(
                    self.num_trials, self.num_bins, self.num_units
                ).transpose(1, 0, 2)

                tavg_sc = get_tavg_sc_cond(
                    robs_3d[i, :, :],
                    self.trial_data,
                    regr=regr,
                    robs_to_subtract=robs_to_subtract_3d[i, :, :],
                    subtract_robs=subtract_baseline,
                )

                for k in self.sc_tavg[regr].keys():
                    self.sc_tavg[regr][k].extend(tavg_sc[k])

            self.sc_tavg[regr] = {k: np.array(v) for k, v in self.sc_tavg[regr].items()}

        def plot_sctavg_weights(self, ax=None, regr="response", subtract_baseline=True):
            if not hasattr(self, "sc_tavg") or regr not in self.sc_tavg.keys():
                self.get_sctavg_weights(
                    regr=regr,
                    baseline_robs=self.robs_tavg,
                    subtract_baseline=subtract_baseline,
                )
            if ax is None:
                fig, ax = plt.subplots(figsize=(2, 2), tight_layout=True)

            if regr == "response":
                p_pos = (self.trial_data.response == 1).mean()
                p_neg = (self.trial_data.response == -1).mean()

                robs_resid_pos = self.sc_tavg[regr]["left"]
                robs_resid_neg = self.sc_tavg[regr]["right"]
            elif regr == "rewarded":
                p_pos = (self.trial_data.rewarded == 1).mean()
                p_neg = (self.trial_data.rewarded == 0).mean()

                robs_resid_pos = self.sc_tavg[regr]["corr"]
                robs_resid_neg = self.sc_tavg[regr]["incorr"]

            self.robs_bweights = p_pos * robs_resid_pos - p_neg * robs_resid_neg  # / 2
            idxs = [
                self.tv_idxs[k] for k in [f"{regr}_{i}" for i in range(self.num_bins)]
            ]
            self.bweights = np.concatenate(self.encoder_weights[:, idxs].T)

            ax.scatter(
                self.robs_bweights,
                self.bweights,
                s=0.5,
                alpha=0.5,
                vmin=1e-5,
                vmax=1e5,
                c=np.tile(self.encoder.alpha_, self.num_bins),
                cmap="viridis",
                norm="log",
            )

            mn = min(min(self.robs_bweights), min(self.bweights))
            mx = max(max(self.robs_bweights), max(self.bweights))
            ax.plot(
                [1.05 * mn, 1.05 * mx],
                [1.05 * mn, 1.05 * mx],
                color="#666666",
                linewidth=0.7,
                linestyle="--",
                zorder=0,
            )
            ax.axhline(y=0, color="k", linewidth=0.5)
            ax.axvline(x=0, color="k", linewidth=0.5)

            ax.set_xlabel(f"resid spk count, {regr}")
            ax.set_ylabel(f"beta weight, {regr}")

        def view_fits(self, reg="DLS", model="encoder", mode="time"):
            if not hasattr(self, "regions"):
                self.get_data()
            if reg not in self.regions:
                raise ValueError(f"{reg} must be in {self.regions}")

            if (
                not hasattr(self, "robs_predict")
                or model not in self.robs_predict.keys()
            ):
                if model == "encoder":
                    self.encoder_predict()
                elif model == "baseline":
                    self.baseline_predict()
                else:
                    raise ValueError(
                        f"valid arguments for model are 'encoder' and 'baseline,' not {model}"
                    )

            if model == "baseline":
                r = FitRenderer(
                    y=self.robs_tavg[:, self.reg_idxs[reg]] * (1 / self.stepsize_s),
                    yhat=self.robs_predict["baseline"][
                        :: self.num_bins, self.reg_idxs[reg]
                    ]
                    * (1 / self.stepsize_s),  # grab the first tbin, all tbins are equal
                    ylabel="Firing Rate (avg, sp/s)",
                    add_r2=False,
                    mode="lite",
                )

            elif model == "encoder":
                if not hasattr(self, "scores"):
                    self.get_r2()

                def _transform(robs):
                    return robs.reshape(
                        self.num_trials, self.num_bins, self.num_units
                    ).transpose(1, 0, 2)

                if mode == "time":
                    r = FitRendererTime(
                        x=self.tbin_centers,
                        y=_transform(self.robs)[:, :, self.reg_idxs[reg]]
                        * (1 / self.stepsize_s),
                        yhat=_transform(self.robs_predict[model])[
                            :, :, self.reg_idxs[reg]
                        ]
                        * (1 / self.stepsize_s),
                        ylabel="fr (sp/s)",
                        rsquared=self.scores[model][self.reg_idxs[reg]],
                    )
                elif mode == "full":
                    return NotImplementedError()
                else:
                    raise ValueError("mode can only be 'time' or 'full'")

            return NeuronViewer(
                num_units=self.psths[reg].shape[0], render_func=r, fig_dir=FIGURES_DIR
            )

        def view_weights(
            self, reg="DLS", regr="response", peth_mode="response", mode="trace"
        ):
            if not hasattr(self, "encoder_weights"):
                self.fit_encoder()

            if mode == "trace":
                r = PETHWeightRendererTime(
                    weights=self.encoder_weights[self.reg_idxs[reg], :],
                    tv=regr,
                    weight_idxs=self.tv_idxs,
                    mode="trace",
                    num_bins=self.num_bins,
                    tre_mode="dme",
                    peths=get_psths_cond(
                        self.psths[reg], self.trial_data, mode=peth_mode
                    ),
                    binwidth_s=0.1,
                    tbin_centers=self.tbin_centers,
                )
            elif mode == "matrix":
                return NotImplementedError()
            else:
                raise ValueError("valid arguments are 'trace' and 'matrix'")

            return NeuronViewer(
                num_units=self.psths[reg].shape[0], render_func=r, fig_dir=FIGURES_DIR
            )

        def bootstrap(self):

            pass

    TimeResolvedEncoder.__name__ = f"TimeResolved{enc_class.__name__}"
    TimeResolvedEncoder.__qualname__ = TimeResolvedEncoder.__name__
    return TimeResolvedEncoder


class Bootstrapper:
    def __init__(
        self,
        subj_id,
        sess_id,
        enc_class,
        pivot=None,
        n=100,
        **kwargs,
    ):
        self.subj_id = subj_id
        self.sess_id = sess_id

        self.n = n

        self.enc_class = enc_class

        self.enc = enc_class(subj_id=subj_id, sess_id=sess_id, **kwargs)
        self.enc.fit_encoder()

        self.pivot = pivot

        if self.pivot is not None and self.pivot not in self.enc.tv_idxs.keys():
            raise ValueError(f"{self.pivot} is not in {self.enc.tv_idxs.keys()}")

        self.num_units, self.num_regr = self.enc.encoder_weights.shape
        self.num_trials = self.enc.num_trials
        self.tv_idxs = self.enc.tv_idxs

        try:
            self.encoders = [
                enc_class(
                    subj_id=subj_id,
                    sess_id=sess_id,
                    replace=True,
                    random_state=i,
                    **kwargs,
                )
                for i in range(self.n)
            ]
        except ValueError:
            self.encoders = [
                enc_class(subj_id=subj_id, sess_id=sess_id, random_state=i, **kwargs)
                for i in range(self.n)
            ]

    def fit(self):
        self.encoder_weights_bs = np.zeros((self.n, self.num_units, self.num_regr))
        if self.enc_class is StrategyEncoder or hasattr(self.enc, "strategy_filter"):
            self.idxs = np.zeros((self.n, self.num_trials))

        for i, enc in enumerate(self.encoders):
            if self.pivot is not None:
                enc.build_dm()
                enc.tvs[:, enc.tv_idxs[self.pivot]] = np.random.permutation(
                    enc.tvs[:, enc.tv_idxs[self.pivot]]
                )
            enc.fit_encoder()

            self.encoder_weights_bs[i] = enc.encoder_weights
            if hasattr(self, "idxs"):
                self.idxs[i] = enc.idxs

        if hasattr(self.enc, "strategy_filter"):
            if self.enc.strategy_filter == "mb":
                key = 1
            elif self.enc.strategy_filter == "mf":
                key = -1

            strategy_idxs = np.where(self.enc.encoder_ref.trial_data.strategy == key)[0]

            assert np.min(self.idxs) >= np.min(strategy_idxs) and np.max(
                self.idxs
            ) <= np.max(strategy_idxs)

    def get_bweight_stats(self):
        if not hasattr(self, "encoder_weights_bs"):
            self.fit()

        self.bweight_stats = {
            "mu": self.encoder_weights_bs.mean(axis=0),
            "sem": sem(self.encoder_weights_bs, axis=0),
        }

        # refer to https://stat20.berkeley.edu/spring-2024/4-generalization/02-confidence-intervals/notes.html
        self.bweight_stats["ci_h"] = 1.96 * (self.bweight_stats["sem"])
        self.bweight_stats["ci_lo"] = (
            self.bweight_stats["mu"] - self.bweight_stats["ci_h"]
        )
        self.bweight_stats["ci_hi"] = (
            self.bweight_stats["mu"] + self.bweight_stats["ci_h"]
        )


class BootstrapperShuffle:
    def __init__(
        self,
        subj_id,
        sess_id,
        enc_class,
        pivots=None,
        n=100,
        **kwargs,
    ):
        self.subj_id = subj_id
        self.sess_id = sess_id

        self.bs_emp = Bootstrapper(
            subj_id=subj_id,
            sess_id=sess_id,
            enc_class=enc_class,
            pivot=None,
            n=n,
            **kwargs,
        )

        self.enc = self.bs_emp.enc
        self.tv_keys = self.enc.tv_keys
        self.tv_idxs = self.enc.tv_idxs

        if pivots is None:
            self.pivots = list(self.bs_emp.enc.tv_idxs.keys())
        else:
            self.pivots = pivots

        self.bss = [
            Bootstrapper(
                subj_id=subj_id,
                sess_id=sess_id,
                enc_class=enc_class,
                pivot=pivot,
                n=n,
                **kwargs,
            )
            for pivot in self.pivots
        ]

    def fit(self):
        print("emp")
        self.bs_emp.fit()
        self.encoder_weights_bs_emp = self.bs_emp.encoder_weights_bs

        self.encoder_weights_bs_null = np.zeros_like(self.bs_emp.encoder_weights_bs)

        for bs in self.bss:
            print(bs.pivot)
            bs.fit()

            pivot_idx = self.tv_idxs[bs.pivot]
            self.encoder_weights_bs_null[:, :, pivot_idx] = bs.encoder_weights_bs[
                :, :, pivot_idx
            ]

    def get_bweight_stats(self):
        if not hasattr(self.bs_emp, "bweight_stats"):
            self.fit()

        print("emp, -")
        self.bs_emp.get_bweight_stats()
        self.bweight_stats_emp = self.bs_emp.bweight_stats

        self.bweight_stats_null = {
            metric: np.zeros_like(metric_arr)
            for metric, metric_arr in self.bweight_stats_emp.items()
        }

        for bs in self.bss:
            print(bs.pivot)
            bs.get_bweight_stats()

            pivot_idx = self.tv_idxs[bs.pivot]
            for metric in self.bweight_stats_null.keys():
                self.bweight_stats_null[metric][:, pivot_idx] = bs.bweight_stats[
                    metric
                ][:, pivot_idx]

    def get_ci_idxs(self):
        if not hasattr(self, "bweight_stats_emp"):
            self.get_bweight_stats()
        self.ci_idxs = {
            pivot: np.where(
                (
                    self.bweight_stats_emp["mu"][:, self.tv_idxs[pivot]]
                    > self.bweight_stats_null["ci_hi"][:, self.tv_idxs[pivot]]
                )
                | (
                    self.bweight_stats_emp["mu"][:, self.tv_idxs[pivot]]
                    < self.bweight_stats_null["ci_lo"][:, self.tv_idxs[pivot]]
                )
            )[0]
            for pivot in self.pivots
        }

        self.ci_idxs_reg = {
            pivot: {
                reg: np.intersect1d(self.ci_idxs[pivot], self.enc.reg_idxs[reg])
                for reg in self.enc.regions
            }
            for pivot in self.pivots
        }
