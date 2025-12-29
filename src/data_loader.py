import pandas as pd
from pathlib import Path

def loadData(samplefrac = None , random_state = 42):

    project_root = Path(__file__).resolve().parent.parent

    csv_path = (
        project_root
        / "data"
        / "raw"
        / "training.1600000.processed.noemoticon.csv"
    )


    #print("project_root:", project_root)
    #print("csv_path:", csv_path)
    #print("csv_path exists:", csv_path.exists())

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found at: {csv_path}")


    df = pd.read_csv(
        csv_path,
        encoding="latin-1",
        header=None
    )

    df.columns = ["target", "id", "date", "query", "user", "text"]

    df['label'] = df['target'].map({0:0, 4:1})

    df = df[['text', 'label']]


    if samplefrac is not None:
        df = df.sample(frac=samplefrac, random_state=random_state)


    return df