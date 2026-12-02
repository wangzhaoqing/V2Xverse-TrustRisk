from pathlib import Path
from carry_core import read,verify
def main():
    folder=Path(__file__).resolve().parent;hashes=read(folder/'MANIFEST.sha256.json');verify(folder,hashes)
    print('Continuation package integrity OK (%s files); NOT CARLA validation.'%len(hashes),flush=True)
if __name__=='__main__':main()
