
from .centralized import Centralized
from .erdos_renyi import ErdosRenyiGraph
from .one_peer_exp_graph import OnePeerExpGraph
from .ring import Ring
from .torus import Torus

########################################################################################################################

TOPOLOGY_REGISTRY = {
    'ring': Ring,
    'torus': Torus,
    'er': ErdosRenyiGraph,
    'one-peer-exp': OnePeerExpGraph,
    'centralized': Centralized
}

########################################################################################################################

def get_topology(topology, **kwargs):
    assert topology in TOPOLOGY_REGISTRY, "Topology {} is unknown/unsupported".format(topology)
    return TOPOLOGY_REGISTRY[topology](**kwargs)

########################################################################################################################