from pathlib import Path
import runpy


SCRIPT_DIR = Path(__file__).resolve().parent


def _run_script(script_name):
    script_path = SCRIPT_DIR / script_name
    print("Koerer: {0}".format(script_path))
    runpy.run_path(str(script_path), run_name="__main__")
    print("Faerdig: {0}".format(script_path))
    print()


def main():
    _run_script("21_logit_model_b.py")
    _run_script("22_Lasso_model_b.py")


if __name__ == "__main__":
    main()
