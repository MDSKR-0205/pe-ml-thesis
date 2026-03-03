from src.build_dataset import run_build


if __name__ == "__main__":
    try:
        run_build()
    except Exception as e:
        print("01_build_dataset failed:")
        print(e)
        raise