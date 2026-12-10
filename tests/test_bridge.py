def test_rust_bridge_reports_version():
    from boxbox import _sim
    assert _sim.version() == "0.1.0"
