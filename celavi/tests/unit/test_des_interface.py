import pandas as pd
import pytest

from celavi.pylca_celavi import des_interface
from celavi.pylca_celavi.des_interface import PylcaCelavi


def build_runner(tmp_path, use_shortcut, shortcut_path, output_name):
    runner = PylcaCelavi.__new__(PylcaCelavi)
    runner.data_dir = tmp_path
    runner.data_sent_path = tmp_path / (output_name + "_input.csv")
    runner.lcia_des_path = tmp_path / (output_name + "_lcia.csv")
    runner.shortcutlca_path = shortcut_path
    runner.use_shortcut_lca_calculations = use_shortcut
    runner.verbose = False
    runner.run_id = 0
    runner.liaison_process_bridge = None
    runner.additional_inventories = []
    runner.liaison_reeds_project_name = ""
    runner.liaison_reeds_database = ""
    runner.celavi_lca_project = ""
    runner.pv_module_chars = {}
    runner.bw = None
    runner.lca_database = pd.DataFrame(
        columns=["lcia", "unit", "year", "method", "stage", "state", "value"]
    )
    return runner


def test_live_lcia_output_is_mass_scaled_like_shortcut(tmp_path, monkeypatch):
    shortcut_path = tmp_path / "lca_db.csv"
    flow = pd.DataFrame(
        [
            {
                "flow quantity": 10.0,
                "state": "PA",
                "year": 2031,
                "stage": "electrical steel smelting from esteel scrap",
                "material": "electrical steel",
                "facility_id": "G10000359",
                "route_id": "",
                "flow unit": "kg",
            }
        ]
    )

    def calculate_lcia(
        flow_df, year, facility_id, stage, material, unit, route_id, state, *args
    ):
        return (
            pd.DataFrame(
                [
                    {
                        "lcia": "Global Warming",
                        "value": 24.0,
                        "unit": "kg CO2-Eq",
                        "year": year,
                        "method": "TRACI2.1",
                        "stage": stage,
                        "state": state,
                        "facility_id": "G10000359",
                        "material": "electrical steel",
                        "route_id": "",
                    }
                ]
            ),
            float(flow_df.iloc[0]["flow quantity"]),
        )

    monkeypatch.setattr(des_interface, "liaison_lci", calculate_lcia)
    live_runner = build_runner(tmp_path, False, shortcut_path, "live")
    live_result = live_runner.pylca_run_main(flow)

    assert live_result.loc[0, "impact"] == pytest.approx(24.0)
    cache = pd.read_csv(
        shortcut_path,
        header=None,
        names=["lcia", "unit", "year", "method", "stage", "state", "value"],
    )
    assert cache.loc[0, "value"] == pytest.approx(2.4)

    monkeypatch.setattr(
        des_interface,
        "liaison_lci",
        lambda *args, **kwargs: pytest.fail("Expected the cached LCA result"),
    )
    shortcut_runner = build_runner(tmp_path, True, shortcut_path, "shortcut")
    shortcut_result = shortcut_runner.pylca_run_main(flow)

    assert shortcut_result.loc[0, "impact"] == pytest.approx(24.0)
