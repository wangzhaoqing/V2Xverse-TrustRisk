from pathlib import Path
from artifact_io import read,verify
def main():
    p=Path(__file__).resolve().parent;m=read(p/"MANIFEST.sha256.json");verify(p,m);print("Package integrity OK (%d files); diagnostic profiling only; NOT CARLA validation."%len(m))
if __name__=="__main__":main()
