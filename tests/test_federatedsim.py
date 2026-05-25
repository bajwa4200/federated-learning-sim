import numpy as np
from federatedsim.core import make_clients, fedavg, train_local

def test_clients_count():
    assert len(make_clients(4)) == 4

def test_fedavg_accuracy():
    r = fedavg(rounds=8, seed=1)
    assert r["accuracy"] > 0.5

def test_weights_shape():
    r = fedavg(seed=2)
    assert r["weights"].shape == (2, 3)

def test_local_train():
    x, y = make_clients(2, 30, seed=0)[0]
    w, b = train_local(x, y, np.zeros((2, 2)), np.zeros(2))
    assert w.shape == (2, 2)

def test_bias_vector():
    assert fedavg(seed=3)["bias"].shape == (3,)
