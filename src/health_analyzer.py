"""Klass med analyser och visualiseringar för hälsostudien."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_squared_error,
                             r2_score, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_predict, train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from .stats_utils import (
    bootstrap_ci,
    bootstrap_diff_ci,
    cramers_v,
    normal_ci,
    permutation_test,
    simulate_power,
)

sns.set_theme(style="whitegrid")

class HealthAnalyzer:
    """Samlar statistik, grafer, regression och PCA för hälsodata."""
    NUMERIC_COLS = ["age", "weight", "height", "systolic_bp", "cholesterol"]

    def __init__(self, df: pd.DataFrame):
        """Skapar analysobjekt från rensade data."""
        self.df = df.copy()
        self.df["bmi"] = self.df["weight"] / (self.df["height"] / 100) ** 2
        
        #Koda kategorier så att de kan användas i modeller
        self.df["sex_num"] = self.df["sex"].map({"F": 0, "M": 1})
        self.df["smoker_num"] = self.df["smoker"].map({"No": 0, "Yes":1})
        self.explained_variance_ = None
        self.pca_scores_ =None
        self.pca_disease_ = None

    def descriptive_stats(self):
        """Returnerar medel, median, minimum, maximum."""
        return self.df[self.NUMERIC_COLS].agg(["mean", "median", "min", "max"]).T.round(2)

    def disease_rate(self):
        """Returnerar andelen deltagare med sjukdom."""
        return float(self.df["disease"].mean())

    def plot_histogram(self, col="systolic_bp", bins=20):
        """Ritar histogram och täthetskurva för en numerisk variabel."""
        plt.figure(figsize=(7, 4))
        sns.histplot(self.df[col].dropna(), bins=bins, kde=True, color="steelblue")
        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Number of participants")
        plt.tight_layout()
        plt.show()

    def plot_boxplot_by_sex(self, col="weight"):
        """Jämför en variable mellan kvinnor och män."""
        plt.figure(figsize=(6, 4))
        sns.boxplot(data=self.df, x="sex", y=col, order=["F", "M"])
        plt.title(f"{col} by sex")
        plt.xlabel("Sex (F = female, M = male)")
        plt.ylabel(col)
        plt.tight_layout()
        plt.show()

    def plot_smoker_share(self):
        """Ritar andelen rökare och icke-rökare."""
        andel = self.df["smoker"].value_counts(normalize=True).reindex(["No", "Yes"]).fillna(0) * 100
        plt.figure(figsize=(5, 4))
        plt.bar(["Non-smoker", "smoker"], andel.values, color=["seagreen", "indianred"])
        plt.title("Share of smokers and non-smokers")
        plt.xlabel("Smoking status")
        plt.ylabel("Share of participants (%)")
        plt.tight_layout()
        plt.show()

    def plot_disease_by_sex(self):
        """Ritar sjukdomsförekost separat för värje kön."""
        andel = self.df.groupby("sex")["disease"].mean().reindex(["F", "M"]) * 100
        plt.figure(figsize=(5, 4))
        plt.bar(["Female", "Male"], andel.values, color=["orchid", "royalblue"])
        plt.title("Disease prevalence by sex")
        plt.xlabel("Sex")
        plt.ylabel("Participants with disease (%)")
        plt.tight_layout()
        plt.show()

    def plot_correlation_heatmap(self):
        """Ritar korrelationsmatris för numeriska och kokade variabler."""
        Kolumner = self.NUMERIC_COLS + ["bmi", "sex_num", "smoker_num", "disease"]
        plt.figure(figsize=(9, 7)) 
        sns.heatmap(self.df[Kolumner].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
        plt.title("Correlation matrix")
        plt.tight_layout()
        plt.show()

    def simulate_disease(self, n=1000):
        """Simulerar sjukdomstatus för n personer med observerad sannolikhet."""
        if n < 1:
            raise ValueError("n måste vara minst 1.")
        verklig_andel = self.disease_rate()
        rng = np.random.default_rng(42)
        sim_personer = rng.binomial(1, verklig_andel, size=n) 
        sim_andel = float(sim_personer.mean())
        return {"real": verklig_andel, "simulated": sim_andel, "diffrence": abs(verklig_andel - sim_andel),}

    def confidence_intervals(self, col="systolic_bp"):
        """Beräknar 95-procentiga konfidensintervall med två metoder."""
        data = self.df[col].dropna().to_numpy() 

        return {
            "normal": normal_ci(data),
            "bootstrap": bootstrap_ci(data, seed=42),
}
    def test_smoker_bp(self, n_perm=10000):
        """Jämför blodtryck hos rökare och icke-rökare."""
        rokare = self.df.loc[self.df["smoker"] == "Yes", "systolic_bp"].dropna().to_numpy()
        
        icke_rokare = self.df.loc[self.df["smoker"] == "No", "systolic_bp"].dropna().to_numpy()
        
        if min(len(rokare), len(icke_rokare)) < 2:
            raise ValueError("Båda grupperna behöver minst två deltagare.")
        
        # Welch-testet jämför gruppmedel och tillåter olika varianser.
        t_res = stats.ttest_ind(rokare, icke_rokare, equal_var=False, alternative="greater",)
        obs_diff, p_perm, _ = permutation_test(rokare, icke_rokare, n_perm=n_perm, seed=42,)
        diff_ci = bootstrap_diff_ci(rokare, icke_rokare, seed=42,)
        return {
            "mean_smokers": float(rokare.mean()),
            "mean_nonsmokers": float(icke_rokare.mean()),
            "diff": float(obs_diff),
            "p_permutation": float(p_perm),
            "t_stat": float(t_res.statistic),
            "p_ttest": float(t_res.pvalue),
            "diff_ci_bootstrap": diff_ci,
            }  

    def simple_regression(self, x_col="age", y_col="systolic_bp"):
        """Beräknar enkel regression med en designmatris och lstsq."""
        data = self.df[[x_col, y_col]].dropna()
        x = data[x_col].to_numpy(dtype=float)
        y = data[y_col].to_numpy(dtype=float)
        if len(x) < 2:
            raise ValueError("Minst två kompletta observationer krävs.")
        x = np.column_stack([np.ones(len(x)), x])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        y_hat = x @ beta
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - np.sum((y - y_hat) **2) / ss_tot if ss_tot > 0 else np.nan
        return {"intercept": float(beta[0]), "slope": float(beta[1]), "r2": float(r2)}

    def plot_regression(self, x_col="age", y_col="systolic_bp"):
        """Ritar observationer och enkel regressionslinje."""
        res = self.simple_regression(x_col, y_col)
        data = self.df[[x_col, y_col]].dropna()
        x_line = np.linspace(data[x_col].min(), data[x_col].max(), 100)
        plt.figure(figsize=(7, 4))
        plt.scatter(data[x_col], data[y_col], alpha=0.4, s=12, label="Participants")
        plt.plot(x_line, res["intercept"] + res["slope"] * x_line, color="red", label=f"Fit (R²={res['r2']:.2f})")
        plt.title(f"{y_col} vs {x_col}")
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.legend()
        plt.tight_layout()
        plt.show()

    def pca_analysis(self, cols=None):
        """Utför PCA efter standardisering och returnerar komponentladdningar."""
        if cols is None:
            cols = ["age", "weight", "height", "systolic_bp", "cholesterol"]
            
            # Använd samma kompletta rader för PCA och sjukdomsstatus.
            data = self.df[cols + ["disease"]].dropna()
            if len(data) < 2:
                raise ValueError("För få kompletta rader för PCA.")
            
            Z = StandardScaler().fit_transform(data[cols])
            pca = PCA()
            self.pca_scores_ = pca.fit_transform(Z)
            self.explained_variance_ = pca.explained_variance_ratio_
            self.pca_disease_ = data["disease"].to_numpy()
            
            loadings = pd.DataFrame(pca.components_.T, index=cols,
                                    columns=[f"PC{i + 1}" for i in range(len(cols))])
            return loadings.round(3)

    def plot_pca(self):
        """Ritar förklarad varians och deltagare i PC1-PC"_planet."""
        if self.explained_variance_ is None:
            self.pca_analysis()

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].bar(range(1, len(self.explained_variance_) + 1), self.explained_variance_ * 100)
        axes[0].set_title("Explained variance per component")
        axes[0].set_xlabel("Principal component")
        axes[0].set_ylabel("Explained variance (%)")
        scatter = axes[1].scatter(self.pca_scores_[:, 0],
                                  self.pca_scores_[:, 1],
                                  c=self.pca_disease_,
                                  cmap="coolwarm", alpha=0.5, s=12,)

        axes[1].set_title("PCA: PC1 vs PC2")
        axes[1].set_xlabel("PC1")
        axes[1].set_ylabel("pc2")
        fig.colorbar(scatter, ax=axes[1], label="Disease (0 or 1)")
        plt.tight_layout()
        plt.show()

    def multiple_regression(self, features=None, target="systolic_bp"):
        """Tränar multipel regression och utvärderar på testdata."""
        features = features or ["age", "weight", "height", "cholesterol", "smoker_num", "sex_num"]
        data = self.df[features + [target]].dropna()
        if len(data) < 10:
            raise ValueError("För få kompletta observationer för regression.")

        X, y = data[features], data[target]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Anpassa skalaren endast på träningsdata för att undvika dataläckage.
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        model = LinearRegression().fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        # Räkna om till koefficienter per enhet (mmHg per enhet av variabeln)
        coef_per_enhet = model.coef_ / scaler.scale_
        intercept = model.intercept_ - np.sum(coef_per_enhet * scaler.mean_)

        # Standardisera målvariabeln med träningsdata för jämförbara koefficienter.
        y_std = y_train.std(ddof=0)
        if y_std == 0:
            raise ValueError("Målvariabeln saknar variation.")
        std_model = LinearRegression().fit(
            X_train_scaled, (y_train - y_train.mean()) / y_std
        )


        # Skalning utförs inom varje fold vid korsvalidering.
        cv_model = make_pipeline(StandardScaler(), LinearRegression())
        cv_scores = cross_val_score(cv_model, X, y, cv=5, scoring="r2")

        return {
            "coefficients": pd.Series(coef_per_enhet, index=features).round(3),
            "intercept": float(intercept),
            "std_coefficients": pd.Series(std_model.coef_, index=features).round(3),
            "intercept": float(model.intercept_),
            "r2_test": float(r2_score(y_test, y_pred)),
            "rmse_test": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "r2_cv_mean": float(cv_scores.mean()),
            "y_test": y_test.to_numpy(),
            "y_pred": y_pred,
        }
    
    def plot_predicted_vs_actual(self, res):
        """Jämför predikterade och observerade blodtrycksvärden."""
        y_test, y_pred = res["y_test"], res["y_pred"]
        lo = min(y_test.min(), y_pred.min())
        hi = max(y_test.max(), y_pred.max())
        plt.figure(figsize=(5.5, 5))
        plt.scatter(y_test, y_pred, alpha=0.5, s=15)
        plt.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
        plt.title("Predicted vs actual blood pressure")
        plt.xlabel("Actual systolic BP (mmHg)")
        plt.ylabel("Predicted systolicBP (mmHg)")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_coefficients(self, res):
        """Ritar standardiserade regressionskoefficienter."""
        koef = res["std_coefficients"].sort_values()
        plt.figure(figsize=(7, 4))
        plt.barh(koef.index, koef.values, color="teal")
        plt.axvline(0, color="black", linewidth=0.8)
        plt.title("Standardized regression coefficients")
        plt.xlabel("Standardized coefficients")
        plt.tight_layout()
        plt.show()

    def plot_residuals(self, res):  
        """Ritar residualer mot predikterat värde"""
        residualer = res["y_test"] - res["y_pred"]
        plt.figure(figsize=(7, 4))
        plt.scatter(res["y_pred"], residualer, alpha=0.5, s=15)
        plt.axhline(0, color="red", linestyle="--")
        plt.title("Residuals vs predicted values")
        plt.xlabel("Predicted systolic BP (mmHg)")
        plt.ylabel("Residual (mmHg)")
        plt.tight_layout()
        plt.show()

    def power_analysis(self, effects=None, n_sim=1000, plot=True):
        """Beräknar power för flera antagna sanna medelskillnader."""
        effects = list(range(0, 11)) if effects is None else list(effects)
        n1 = int((self.df["smoker"] == "Yes").sum())    
        n2 = int((self.df["smoker"] == "No").sum())
        sd = float(self.df["systolic_bp"].std(ddof=1))
        power = [
            simulate_power(n1, n2, diff, sd, n_sim=n_sim, seed=42 + i)
            for i, diff in enumerate(effects)
        ]
        result = pd.DataFrame({"true_diff": effects, "power": power})
        if plot:
            plt.figure(figsize=(7, 4))
            plt.plot(result["true_diff"], result["power"], marker="o")
            plt.axhline(0.8, color="gray", linestyle="--", label="80% power")
            plt.title("Power of one-sided Welch t-test")
            plt.xlabel("True diffrence in mean systolic BP (mmHg)")
            plt.ylabel("Power")
            plt.legend()
            plt.tight_layout()
            plt.show()
        return result    

    def disease_association(self, col="sex"):
        """Testar samband mellan sjukdom och en kategorisk variabel."""
        if col not in ["sex", "smoker"]:
            raise ValueError("col måste vara 'sex' eller 'smoker'.")
        
        tabell = pd.crosstab(self.df[col], self.df["disease"])
        chi2, p_varde, frihetsgrader, forvantat = stats.chi2_contingency(tabell)

        resultat = {
            "table": tabell,
            "chi2": float(chi2),
            "dof": int(frihetsgrader),
            "p": float(p_varde),
            "cramers_v": cramers_v(chi2, int(tabell.to_numpy().sum()), min(tabell.shape) - 1),
            "min_expected": float(forvantat.min()),
            }
        
        # Vid 2x2-tabell med små förväntade frekvenser används även Fisher's exact test
        if tabell.shape == (2, 2) and forvantat.min() < 5:
            resultat["p_fisher"] = float(stats.fisher_exact(tabell)[1])
        return resultat
    
    def normality_test(self, col="systolic_bp"):
        """Utför Shapiro-Wilk-test separat för rökare och icke-rökare."""
        result={}
        for grupp, namn in [("Yes", "Smokers"), ("No", "Non-smokers")]:
            data = self.df.loc[self.df["smoker"] == grupp, col].dropna().to_numpy()
            if len(data) < 3:
                result[namn] = {"W": np.nan, "p": np.nan}
                continue
            if len(data) > 5000:
                rng = np.random.default_rng(42)
                data = rng.choice(data, 5000, replace=False)
            w, p = stats.shapiro(data)
            result[namn] = {"W": float(w), "p": float(p)}
        return result

    def plot_qq_by_smoker(self, col="systolic_bp"):
        """Ritar Q-Q-diagram för rökare och icke-rökare."""
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        
        for ax, grupp, namn in zip(axes, ["Yes", "No"], ["Smokers", "Non-smokers"],):
            data = self.df.loc[self.df["smoker"] == grupp, col].dropna()
            stats.probplot(data, dist="norm", plot=ax)
            ax.set_title(f"Q-Q plot: {col} ({namn})")
            ax.set_xlabel("Theoretical quantiles")
            ax.set_ylabel("Sample quantiles")
        plt.tight_layout()
        plt.show()

    def logistic_regression(self, features=None):
        """Förutsäger sjukdom med logistisk regression."""
        features = features or ["age", "bmi", "systolic_bp", "cholesterol", "smoker_num", "sex_num"]
        
        data = self.df[features + ["disease"]].dropna()
        X = data[features]
        y = data["disease"]
            
        if y.nunique() != 2 or y.value_counts().min() < 2:
            raise ValueError("Båda sjukdomsklasserna behöver minst två deltagare.")
            
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y,)
            
        # Anpassa skalningen på träningsdata och använd den sedan på testdata.
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
            
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train_scaled, y_train)
            
        sannolikheter = model.predict_proba(X_test_scaled)[:, 1]
        prediktioner = (sannolikheter >= 0.5).astype(int)
            
        return {
            "accuracy": float(accuracy_score(y_test, prediktioner)),
            "baseline_accuracy": float(max(y_test.mean(), 1 - y_test.mean())),
            "roc_auc": float(roc_auc_score(y_test, sannolikheter)),
            "odds_ratios": pd.Series(np.exp(model.coef_[0]), index=features,).round(3),
            "confusion": confusion_matrix(y_test, prediktioner, labels=[0, 1],),
            "y_test": y_test.to_numpy(),
            "prob": sannolikheter,
            }

    def plot_roc(self, res):
        """Ritar ROC-kurvan för logistisk regression."""
        fpr, tpr, _ = roc_curve(res["y_test"], res["prob"])
        plt.figure(figsize=(5.5, 5))
        plt.plot(fpr, tpr, label=f"AUC = {res['roc_auc']:.2f}")
        plt.plot([0, 1], [0, 1], "r--", label="Random guess")
        plt.xlabel("False positive rate")
        plt.ylabel("True positive rate")
        plt.title("ROC curve for disease prediction")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_odds_ratios(self, res):
        """Ritar odds ratio för varje förklaringsvariabel."""
        odds = res["odds_ratios"].sort_values()
        plt.figure(figsize=(7, 4))
        plt.barh(odds.index, odds.values, color="darkorange")
        plt.axvline(1, color="black", linewidth=0.8)
        plt.title("odds ratios (per 1 SD increase)")
        plt.xlabel("odds ratios")
        plt.tight_layout()
        plt.show()

            


        
              



    

       