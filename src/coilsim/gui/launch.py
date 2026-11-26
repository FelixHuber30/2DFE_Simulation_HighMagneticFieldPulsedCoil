"""coilsim-gui (single coil) and coilsim-dual-gui (two coils): start the Streamlit app in the browser."""
import os
import sys


def _run(app_kind):
    from streamlit.web import cli as stcli
    os.environ["COILSIM_APP"] = app_kind
    app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    sys.argv = ["streamlit", "run", app, "--browser.gatherUsageStats=false", "--server.maxUploadSize=200",
                "--theme.base=light", "--client.toolbarMode=minimal"] + [a for a in sys.argv[1:] if a != "--dual"]
    sys.exit(stcli.main())


def main():
    """single-coil GUI"""
    _run("single")


def main_dual():
    """dual-coil GUI (outer coil with its own capacitor bank)"""
    _run("dual")


if __name__ == "__main__":
    main_dual() if "--dual" in sys.argv else main()
