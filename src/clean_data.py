import pandas as pd

matches = pd.read_csv("matches.csv")

print("Before cleaning:", matches.shape)

# Step 1: Drop no-result matches
matches = matches.dropna(subset=['winner'])

# Step 2: Fix team names
name_fixes = {
    'Delhi Daredevils'           : 'Delhi Capitals',
    'Royal Challengers Bangalore': 'Royal Challengers Bengaluru',
    'Rising Pune Supergiant'     : 'Rising Pune Supergiants',
    'Kings XI Punjab'            : 'Punjab Kings',
}
matches['team1']       = matches['team1'].replace(name_fixes)
matches['team2']       = matches['team2'].replace(name_fixes)
matches['winner']      = matches['winner'].replace(name_fixes)
matches['toss_winner'] = matches['toss_winner'].replace(name_fixes)

# Step 3: Sort by date (VERY important for features)
matches['date'] = pd.to_datetime(matches['date'])
matches = matches.sort_values('date').reset_index(drop=True)

# Step 4: Keep only columns we need
matches = matches[[
    'id', 'season', 'city', 'venue', 'date',
    'team1', 'team2',
    'toss_winner', 'toss_decision',
    'winner'
]]

matches.to_csv("matches_clean.csv", index=False)
print("After cleaning:", matches.shape)
print("Date range:", matches['date'].min(), "to", matches['date'].max())
print("Saved to matches_clean.csv")