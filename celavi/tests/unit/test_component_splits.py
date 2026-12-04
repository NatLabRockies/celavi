from collections import defaultdict, deque
from types import SimpleNamespace

import networkx as nx
import simpy

from celavi.component import Component


class Inventory:
    def __init__(self):
        self.quantity = defaultdict(float)
        self.transactions = []

    def increment_quantity(self, item_name, quantity, timestep):
        self.quantity[item_name] += quantity
        self.transactions.append((item_name, quantity, timestep))


class TransportationTracker:
    def increment_inbound_tonne_km(self, **kwargs):
        pass


class CostGraph:
    def __init__(self, loss_facilities, supply_chain=None, source=None):
        self.loss_facilities = loss_facilities
        self.supply_chain = supply_chain
        self.source = source

    def find_nearest_factype(self, source_node, target_factype, crit):
        return self.loss_facilities[target_factype], 0.0, "colocated"

    def find_upstream_neighbor(self, node_id, crit):
        return {self.source: 0.0}

    def choose_paths(self, source_node):
        return [
            {
                "source": source_node,
                "path": [(source_node, 1, 0.0, "colocated")],
            }
        ]


def build_component(nodes, path_splits, cost_graph, **component_kwargs):
    count_inventories = {node: Inventory() for node in nodes}
    mass_inventories = {node: Inventory() for node in nodes}
    context = SimpleNamespace(
        count_facility_inventories=count_inventories,
        mass_facility_inventories=mass_inventories,
        transportation_trackers={
            node: TransportationTracker() for node in nodes
        },
        cost_graph=cost_graph,
        model_run={},
        current_time_step=0,
        path_dict={
            "path_split": path_splits,
            "permanent_lifespan_facility": [],
        },
        min_year=0,
        timesteps_per_year=1,
        max_timesteps=10,
    )
    component = Component(
        context=context,
        kind="core",
        year=0,
        lifespan_timesteps=1,
        in_use_facility="transformer in use_1",
        virgin_manuf_facility_types=[],
        secondary_manuf_facility_types=[],
        in_use_facility_types=["transformer in use"],
        count_unscaled=100,
        mass_tonnes={"steel": 100.0},
    )
    for key, value in component_kwargs.items():
        setattr(component, key, value)
    return component


def test_eol_applies_consecutive_splits_to_remaining_mass(monkeypatch):
    monkeypatch.setattr(
        "celavi.component.apply_array_uncertainty",
        lambda fraction, model_run: fraction,
    )
    nodes = [
        "split A_1",
        "split B_1",
        "sink_1",
        "landfill A_1",
        "landfill B_1",
    ]
    path_splits = {
        "split A": {"fraction": 0.2, "facility_1": "landfill A"},
        "split B": {"fraction": 0.5, "facility_1": "landfill B"},
        "pass": ["sink"],
    }
    cost_graph = CostGraph(
        {"landfill A": "landfill A_1", "landfill B": "landfill B_1"}
    )
    component = build_component(nodes, path_splits, cost_graph)
    component.pathway = deque(
        [
            ("split A_1", 1, 0.0, "colocated"),
            ("split B_1", 1, 0.0, "colocated"),
            ("sink_1", 1, 0.0, "colocated"),
        ]
    )

    env = simpy.Environment()
    env.process(component.eol_process(env))
    env.run()

    assert component.context.mass_facility_inventories["landfill A_1"].quantity[
        "steel"
    ] == 20.0
    assert component.context.mass_facility_inventories["landfill B_1"].quantity[
        "steel"
    ] == 40.0
    assert component.context.mass_facility_inventories["sink_1"].quantity[
        "steel"
    ] == 40.0
    assert component.mass_tonnes["steel"] == 40.0
    assert component.count == 40.0


def test_terminal_eol_split_leaves_remainder_at_process(monkeypatch):
    monkeypatch.setattr(
        "celavi.component.apply_array_uncertainty",
        lambda fraction, model_run: fraction,
    )
    nodes = ["split A_1", "landfill A_1"]
    path_splits = {
        "split A": {"fraction": 0.3, "facility_1": "landfill A"},
        "pass": [],
    }
    cost_graph = CostGraph({"landfill A": "landfill A_1"})
    component = build_component(nodes, path_splits, cost_graph)
    component.pathway = deque([("split A_1", 1, 0.0, "colocated")])

    env = simpy.Environment()
    env.process(component.eol_process(env))
    env.run()

    assert component.context.mass_facility_inventories["landfill A_1"].quantity[
        "steel"
    ] == 30.0
    assert component.context.mass_facility_inventories["split A_1"].quantity[
        "steel"
    ] == 70.0
    assert component.mass_tonnes["steel"] == 70.0
    assert component.count == 70.0


def test_bol_applies_splits_on_intermediate_manufacturing_path(monkeypatch):
    monkeypatch.setattr(
        "celavi.component.apply_array_uncertainty",
        lambda fraction, model_run: fraction,
    )
    source = "source_1"
    goes = "GOES finishing_1"
    stamping = "transformer core stamping_1"
    in_use = "transformer in use_1"
    landfill_a = "landfill A_1"
    landfill_b = "landfill B_1"
    graph = nx.DiGraph()
    graph.add_edge(source, goes, dist=0.0, route_id="colocated")
    graph.add_edge(goes, stamping, dist=0.0, route_id="colocated")
    graph.add_edge(stamping, in_use, dist=0.0, route_id="colocated")
    nodes = [source, goes, stamping, in_use, landfill_a, landfill_b]
    path_splits = {
        "GOES finishing": {"fraction": 0.1, "facility_1": "landfill A"},
        "transformer core stamping": {
            "fraction": 0.5,
            "facility_1": "landfill B",
        },
        "pass": [],
    }
    cost_graph = CostGraph(
        {"landfill A": landfill_a, "landfill B": landfill_b},
        supply_chain=graph,
        source=source,
    )
    component = build_component(
        nodes,
        path_splits,
        cost_graph,
        in_use_facility=in_use,
        virgin_manuf_facility_types=["source"],
    )

    env = simpy.Environment()
    env.process(component.bol_process(env))
    env.run()

    assert component.context.mass_facility_inventories[landfill_a].quantity[
        "steel"
    ] == 10.0
    assert component.context.mass_facility_inventories[landfill_b].quantity[
        "steel"
    ] == 45.0
    in_use_inputs = [
        quantity
        for item, quantity, _ in component.context.mass_facility_inventories[
            in_use
        ].transactions
        if item == "steel" and quantity > 0
    ]
    assert in_use_inputs == [45.0]
    assert component.mass_tonnes["steel"] == 45.0
    assert component.count == 45.0
