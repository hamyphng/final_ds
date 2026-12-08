"""Baselines, time-decay weights and the averaging ensemble behave as documented."""
import numpy as np
import pandas as pd

from src import models as md


def test_constant_baseline_predicts_fit_median():
    m = md.ConstantBaseline().fit(None, pd.Series([1.0, 2.0, 10.0]))
    assert np.all(m.predict(pd.DataFrame(index=range(4))) == 2.0)


def test_decay_weights_halve_every_half_life():
    w = md.decay_weights(pd.Series([2007, 1997, 1987]), half_life=10)
    assert np.allclose(w, [1.0, 0.5, 0.25])


def test_average_is_the_mean_of_members():
    class Fixed:
        def __init__(self, v): self.v = v
        def fit(self, df, y): return self
        def predict(self, df): return np.full(len(df), self.v)
    m = md.Average("avg", [Fixed(1.0), Fixed(3.0)]).fit(None, None)
    assert np.all(m.predict(pd.DataFrame(index=range(2))) == 2.0)
