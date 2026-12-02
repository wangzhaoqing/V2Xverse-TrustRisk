from pathlib import Path
from artifact_io import read,verify
def main():
    folder=Path(__file__).resolve().parent;m=read(folder/'MANIFEST.sha256.json');verify(folder,m)
    print('Delay extension package integrity OK (%s files); NOT CARLA validation.'%len(m),flush=True)
if __name__=='__main__':main()
