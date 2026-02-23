from src.build_dataset import run_build

if __name__ == "__main__":
    try:
        run_build()
    except Exception as e:
        print(e)
        raise