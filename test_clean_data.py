import pytest
import pandas as pd
import numpy as np
import os
from clean_data import DataQualityAnalyzer, DataVisualizer

@pytest.fixture
def mock_df():
    data = {
        'age': [25, 30, 35, 40, -5, 120, 30, 35, 28, 32], 
        'hours-per-week': [40, 40, 40, np.nan, 40, 40, 40, 40, 40, 40],
        'capital-gain': [0, 1000, 0, 500, 0, 0, 0, 0, 0, 0],
        'capital-loss': [0, 0, 0, 500, 0, 0, 0, 0, 0, 0],
        'dataset_split': ['train'] * 5 + ['test'] * 5
    }
    return pd.DataFrame(data)

@pytest.fixture
def analyzer(mock_df):
    viz = DataVisualizer(output_dir="test_plots")
    return DataQualityAnalyzer(mock_df, viz)

def test_inconsistencies_logic(analyzer, capsys):
    analyzer.check_inconsistencies()
    captured = capsys.readouterr().out
    assert "ERRORE: Trovati 1 record con age negativo" in captured
    assert "ATTENZIONE: 1 record presentano sia capital-gain che capital-loss > 0" in captured

def test_missing_values_detection(analyzer, capsys):
    analyzer.report_missing_values_numerical()
    captured = capsys.readouterr().out
    assert "hours-per-week" in captured
    assert "10.00%" in captured

def test_outlier_detection(analyzer, capsys):
    analyzer.analyze_outliers(num_col='age')
    captured = capsys.readouterr().out
    assert "Trovati 2 outlier su 10 record" in captured

def teardown_module(module):
    if os.path.exists("test_plots"):
        for f in os.listdir("test_plots"):
            os.remove(os.path.join("test_plots", f))
        os.rmdir("test_plots")