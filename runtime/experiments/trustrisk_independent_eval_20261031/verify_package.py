from pathlib import Path
from artifact_io import read,verify
def main():
    folder=Path(__file__).resolve().parent;manifest=read(folder/'MANIFEST.sha256.json');verify(folder,manifest)
    print('Package integrity OK (%s files); offline evaluation and separate10-cell timing runner, NOT CARLA validation.'%len(manifest))
if __name__=='__main__':main()
