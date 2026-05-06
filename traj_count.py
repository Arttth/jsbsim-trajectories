import pandas as pd
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default="trajectories.csv",
                    help="path to output csv file")

args = parser.parse_args()

df = pd.read_csv(args.csv)

unique_count = df['trajectory_id'].nunique()
print(unique_count)