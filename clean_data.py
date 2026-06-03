import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from ucimlrepo import fetch_ucirepo


class DataLoader:
    def __init__(self, dataset_id: int = 2):
        self.dataset_id = dataset_id

    def load_data(self):
        adult = fetch_ucirepo(id=2)
        X = adult.data.features.copy()
        y = adult.data.targets.copy()

        self.df = pd.concat([X, y], axis=1)

        # pulizia dei valori tipo '?' o spazi che fanno casino
        self.df.replace(to_replace=r'^\s*(\?|nan|NaN|N/A|NA)\s*$', value=np.nan, regex=True, inplace=True)

        # colonne numeriche continue - education-num e target li escludo, non ha senso trattarli come numeri
        self.continuous_columns = ['age', 'fnlwgt', 'capital-gain', 'capital-loss', 'hours-per-week']
        self.numeric_columns = self.continuous_columns

        # forzo a float, se c'è qualcosa di strano diventa NaN
        for col in self.numeric_columns:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

        return self.df


class DataVisualizer:
    # DA RIVEDERE
    def __init__(self, output_dir: str = "output_plots"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        plt.style.use('seaborn-v0_8-whitegrid')

    def plot_boxplot_by_category(self, df: pd.DataFrame, num_col: str, cat_col: str):
        plt.figure(figsize=(10, 6))

        categories = df[cat_col].dropna().unique()
        data_to_plot = [df[df[cat_col] == cat][num_col].dropna() for cat in categories]

        plt.boxplot(data_to_plot, labels=categories, patch_artist=True)
        plt.title(f'Outlier: {num_col} per {cat_col}')
        plt.xlabel(cat_col)
        plt.ylabel(num_col)
        plt.xticks(rotation=45)
        plt.tight_layout()

        filepath = os.path.join(self.output_dir, f"outlier_{num_col}_by_{cat_col}.png")
        plt.savefig(filepath)
        plt.close()
        print(f"salvato: {filepath}")

    def plot_distribution(self, data: pd.Series, col_name: str):
        plt.figure(figsize=(8, 5))
        plt.hist(data.dropna(), bins=30, edgecolor='black', alpha=0.7)
        plt.title(f'Distribuzione {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Frequenza')
        plt.tight_layout()

        filepath = os.path.join(self.output_dir, f"distribuzione_{col_name}.png")
        plt.savefig(filepath)
        plt.close()
        print(f"salvato: {filepath}")


class DataQualityAnalyzer:
    def __init__(self, df: pd.DataFrame, visualizer: DataVisualizer):
        self.df = df
        self.viz = visualizer
        self.num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    def report_missing_values_numerical(self):
        print("\n--- VALORI MANCANTI ---")
        total_rows = len(self.df)

        missing_counts = self.df.isnull().sum()
        columns_with_missing = missing_counts[missing_counts > 0].sort_values(ascending=False)

        if columns_with_missing.empty:
            print("Nessun NaN trovato.")
            return

        print(f"Righe totali: {total_rows}")
        print(f"Colonne con mancanti: {len(columns_with_missing)}\n")
        print(f"{'Colonna':<20} | {'Mancanti':<15} | {'%':<10}")
        print("-" * 50)

        for col, count in columns_with_missing.items():
            pct = (count / total_rows) * 100
            print(f"{col:<20} | {count:<15} | {pct:.2f}%")

            missing_indices = self.df[self.df[col].isnull()].index.tolist()
            sample = ", ".join(map(str, missing_indices[:10]))
            print(f"  primi 10 indici: [{sample}...]\n")

    def analyze_outliers(self, num_col: str, cat_col: str = None):
        print(f"\n--- OUTLIERS: {num_col} ---")
        data = self.df[num_col].dropna()

        Q1 = np.percentile(data, 25)
        Q3 = np.percentile(data, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers_series = data[(data < lower_bound) | (data > upper_bound)]
        total_outliers = len(outliers_series)
        pct_outliers = (total_outliers / len(data)) * 100

        print(f"Q1={Q1:.1f}, Q3={Q3:.1f}, IQR={IQR:.1f}")
        print(f"Soglie: [{lower_bound:.1f}, {upper_bound:.1f}]")

        if total_outliers > 0:
            print(f"Outlier trovati: {total_outliers} ({pct_outliers:.2f}%)")
        else:
            print("Nessun outlier.")

        if cat_col and cat_col in self.cat_cols:
            self.viz.plot_boxplot_by_category(self.df, num_col, cat_col)
        print("-" * 60)

    def check_inconsistencies(self):
        print("\n--- INCONSISTENZE ---")

        for col in ['age', 'hours-per-week']:
            negatives = self.df[self.df[col] < 0]
            if not negatives.empty:
                print(f"ERRORE: {len(negatives)} valori negativi in {col}")
            else:
                print(f"OK: nessun negativo in {col}")

        # non ha senso avere gain e loss entrambi > 0
        overlap = self.df[(self.df['capital-gain'] > 0) & (self.df['capital-loss'] > 0)]
        if not overlap.empty:
            print(f"ATTENZIONE: {len(overlap)} record con capital-gain e capital-loss entrambi > 0")
        else:
            print("OK: nessuna sovrapposizione su capital-gain/loss")

    def run_normality_test(self, col_name: str):
        print(f"\n--- NORMALITA': {col_name} ---")
        data = self.df[col_name].dropna()

        # shapiro vuole max 5000 campioni
        sample_data = data.sample(n=4999, random_state=42) if len(data) > 5000 else data

        stat, p_value = stats.shapiro(sample_data)
        print(f"Shapiro-Wilk: stat={stat:.4f}, p={p_value:.4e}")

        if p_value > 0.05:
            print("-> distribuzione normale")
        else:
            print("-> NON normale")

        self.viz.plot_distribution(data, col_name)


if __name__ == "__main__":
    loader = DataLoader()
    df_adult = loader.load_data()
    # print(df_adult.head()) # debug

    visualizer = DataVisualizer()
    analyzer = DataQualityAnalyzer(df_adult, visualizer)

    analyzer.report_missing_values_numerical()
    analyzer.check_inconsistencies()

    analyzer.analyze_outliers(num_col='age', cat_col='income')
    analyzer.run_normality_test(col_name='age')

    analyzer.analyze_outliers(num_col='hours-per-week', cat_col='workclass')
    analyzer.run_normality_test(col_name='hours-per-week')

    print("\nfatto.")