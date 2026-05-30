import pandas as pd

# Load cleaned data
matches = pd.read_csv("matches_clean.csv")

rows = []

for i, row in matches.iterrows():

    team1         = row['team1']
    team2         = row['team2']
    winner        = row['winner']
    toss_winner   = row['toss_winner']
    toss_decision = row['toss_decision']
    venue         = row['venue']

    # Only use past matches
    past = matches.iloc[:i]

    # --- Feature 1: Did team1 win the toss? ---
    toss_won_by_team1 = 1 if toss_winner == team1 else 0

    # --- Feature 2: Did toss winner choose to bat? ---
    toss_bat = 1 if toss_decision == 'bat' else 0

    # --- Feature 3: Team1 overall win rate ---
    team1_matches = past[(past['team1'] == team1) | (past['team2'] == team1)]
    team1_wins    = past[past['winner'] == team1]
    team1_winrate = len(team1_wins) / len(team1_matches) if len(team1_matches) > 0 else 0.5

    # --- Feature 4: Team2 overall win rate ---
    team2_matches = past[(past['team1'] == team2) | (past['team2'] == team2)]
    team2_wins    = past[past['winner'] == team2]
    team2_winrate = len(team2_wins) / len(team2_matches) if len(team2_matches) > 0 else 0.5

    # --- Feature 5: Head to head win rate for team1 ---
    h2h = past[
        ((past['team1'] == team1) & (past['team2'] == team2)) |
        ((past['team1'] == team2) & (past['team2'] == team1))
    ]
    h2h_wins_team1 = h2h[h2h['winner'] == team1]
    h2h_winrate = len(h2h_wins_team1) / len(h2h) if len(h2h) > 0 else 0.5

    # --- Feature 6: Team1 win rate at this venue ---
    venue_matches_t1 = past[
        ((past['team1'] == team1) | (past['team2'] == team1)) &
        (past['venue'] == venue)
    ]
    venue_wins_t1 = past[
        (past['winner'] == team1) & (past['venue'] == venue)
    ]
    venue_winrate_t1 = len(venue_wins_t1) / len(venue_matches_t1) if len(venue_matches_t1) > 0 else 0.5

    # --- Feature 7: Team2 win rate at this venue ---
    venue_matches_t2 = past[
        ((past['team1'] == team2) | (past['team2'] == team2)) &
        (past['venue'] == venue)
    ]
    venue_wins_t2 = past[
        (past['winner'] == team2) & (past['venue'] == venue)
    ]
    venue_winrate_t2 = len(venue_wins_t2) / len(venue_matches_t2) if len(venue_matches_t2) > 0 else 0.5

    # --- Feature 8: Team1 recent form (last 5 matches) ---
    recent_t1 = past[
        (past['team1'] == team1) | (past['team2'] == team1)
    ].tail(5)
    recent_wins_t1 = recent_t1[recent_t1['winner'] == team1]
    recent_form_t1 = len(recent_wins_t1) / len(recent_t1) if len(recent_t1) > 0 else 0.5

    # --- Feature 9: Team2 recent form (last 5 matches) ---
    recent_t2 = past[
        (past['team1'] == team2) | (past['team2'] == team2)
    ].tail(5)
    recent_wins_t2 = recent_t2[recent_t2['winner'] == team2]
    recent_form_t2 = len(recent_wins_t2) / len(recent_t2) if len(recent_t2) > 0 else 0.5

    # --- Feature 10: Win rate difference ---
    winrate_diff = round(team1_winrate - team2_winrate, 4)

    # --- Target: Did team1 win? ---
    team1_won = 1 if winner == team1 else 0

    rows.append({
        'toss_won_by_team1' : toss_won_by_team1,
        'toss_bat'          : toss_bat,
        'team1_winrate'     : round(team1_winrate, 4),
        'team2_winrate'     : round(team2_winrate, 4),
        'h2h_winrate'       : round(h2h_winrate, 4),
        'venue_winrate_t1'  : round(venue_winrate_t1, 4),
        'venue_winrate_t2'  : round(venue_winrate_t2, 4),
        'recent_form_t1'    : round(recent_form_t1, 4),
        'recent_form_t2'    : round(recent_form_t2, 4),
        'winrate_diff'      : winrate_diff,
        'team1_won'         : team1_won
    })

features = pd.DataFrame(rows)
features.to_csv("features_ready.csv", index=False)

print("Features created successfully!")
print(features.head(5))
print("\nShape:", features.shape)