import pandas as pd

# Load the data
matches = pd.read_csv("matches.csv")

# Basic info
print("=== SHAPE (rows, columns) ===")
print(matches.shape)

print("\n=== FIRST 5 ROWS ===")
print(matches.head())

print("\n=== ALL COLUMN NAMES ===")
print(matches.columns.tolist())

print("\n=== ALL TEAMS ===")
teams = sorted(matches['team1'].unique().tolist())
for team in teams:
    print(team)

print("\n=== TOTAL MATCHES PER SEASON ===")
print(matches['season'].value_counts().sort_index())

print("\n=== WINS PER TEAM ===")
print(matches['winner'].value_counts())

print("\n=== ANY MISSING VALUES? ===")
print(matches.isnull().sum())