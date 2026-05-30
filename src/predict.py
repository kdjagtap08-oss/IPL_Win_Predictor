import pandas as pd
import pickle

# Load model and cleaned data
with open("ipl_model.pkl", "rb") as f:
    model = pickle.load(f)

matches = pd.read_csv("matches_clean.csv")

# ── List of all current teams ──────────────────────────────────────────
all_teams = sorted([
    'Chennai Super Kings',
    'Delhi Capitals',
    'Gujarat Titans',
    'Kolkata Knight Riders',
    'Lucknow Super Giants',
    'Mumbai Indians',
    'Punjab Kings',
    'Rajasthan Royals',
    'Royal Challengers Bengaluru',
    'Sunrisers Hyderabad',
])

# ── Helper: get win rate ───────────────────────────────────────────────
def get_winrate(team, past):
    m = past[(past['team1'] == team) | (past['team2'] == team)]
    w = past[past['winner'] == team]
    return len(w) / len(m) if len(m) > 0 else 0.5

# ── Helper: get head to head win rate ─────────────────────────────────
def get_h2h(team1, team2, past):
    h2h = past[
        ((past['team1'] == team1) & (past['team2'] == team2)) |
        ((past['team1'] == team2) & (past['team2'] == team1))
    ]
    wins = h2h[h2h['winner'] == team1]
    return len(wins) / len(h2h) if len(h2h) > 0 else 0.5, len(h2h), len(wins)

# ── Helper: get recent form ────────────────────────────────────────────
def get_recent_form(team, past, n=5):
    recent = past[
        (past['team1'] == team) | (past['team2'] == team)
    ].tail(n)
    wins = recent[recent['winner'] == team]
    return len(wins), len(recent)

# ── Helper: get venue win rate ─────────────────────────────────────────
def get_venue_winrate(team, venue, past):
    m = past[
        ((past['team1'] == team) | (past['team2'] == team)) &
        (past['venue'] == venue)
    ]
    w = past[(past['winner'] == team) & (past['venue'] == venue)]
    return len(w) / len(m) if len(m) > 0 else 0.5

# ── Display team list ──────────────────────────────────────────────────
def show_teams():
    print("\n=== AVAILABLE TEAMS ===")
    for i, team in enumerate(all_teams, 1):
        print(f"  {i}. {team}")

# ── Pick team by number ────────────────────────────────────────────────
def pick_team(prompt, exclude=None):
    while True:
        show_teams()
        choice = input(f"\n{prompt} (enter number): ").strip()
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(all_teams):
                team = all_teams[idx]
                if team == exclude:
                    print("Please pick a different team than Team 1!")
                else:
                    return team
        print("Invalid choice, try again.")

# ── Pick venue ─────────────────────────────────────────────────────────
def pick_venue():
    venues = sorted(matches['venue'].unique().tolist())
    print("\n=== AVAILABLE VENUES ===")
    for i, v in enumerate(venues, 1):
        print(f"  {i}. {v}")
    while True:
        choice = input("\nPick venue (enter number): ").strip()
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(venues):
                return venues[idx]
        print("Invalid choice, try again.")

# ── Main prediction ────────────────────────────────────────────────────
def predict():
    print("\n" + "="*50)
    print("       🏏 IPL MATCH WIN PREDICTOR 🏏")
    print("="*50)

    team1 = pick_team("Pick Team 1")
    team2 = pick_team("Pick Team 2", exclude=team1)
    venue = pick_venue()

    toss_winner_input = input(f"\nWho won the toss? (1 for {team1} / 2 for {team2}): ").strip()
    toss_won_by_team1 = 1 if toss_winner_input == "1" else 0

    toss_decision_input = input("Toss decision? (1 for bat / 2 for field): ").strip()
    toss_bat = 1 if toss_decision_input == "1" else 0

    # Use all past data for predictions
    past = matches.copy()

    team1_winrate    = get_winrate(team1, past)
    team2_winrate    = get_winrate(team2, past)
    h2h_rate, h2h_total, h2h_t1_wins = get_h2h(team1, team2, past)
    venue_wr_t1      = get_venue_winrate(team1, venue, past)
    venue_wr_t2      = get_venue_winrate(team2, venue, past)
    recent_w1, recent_m1 = get_recent_form(team1, past)
    recent_w2, recent_m2 = get_recent_form(team2, past)
    winrate_diff     = round(team1_winrate - team2_winrate, 4)
    recent_form_t1   = recent_w1 / recent_m1 if recent_m1 > 0 else 0.5
    recent_form_t2   = recent_w2 / recent_m2 if recent_m2 > 0 else 0.5

    # Build feature row
    features = pd.DataFrame([{
        'toss_won_by_team1': toss_won_by_team1,
        'toss_bat'         : toss_bat,
        'team1_winrate'    : team1_winrate,
        'team2_winrate'    : team2_winrate,
        'h2h_winrate'      : h2h_rate,
        'venue_winrate_t1' : venue_wr_t1,
        'venue_winrate_t2' : venue_wr_t2,
        'recent_form_t1'   : recent_form_t1,
        'recent_form_t2'   : recent_form_t2,
        'winrate_diff'     : winrate_diff,
    }])

    # Predict
    prob         = model.predict_proba(features)[0]
    team1_prob   = round(prob[1] * 100, 1)
    team2_prob   = round(prob[0] * 100, 1)
    predicted    = team1 if team1_prob > team2_prob else team2

    # ── Print results ──────────────────────────────────────────────────
    print("\n" + "="*50)
    print("           📊 MATCH ANALYSIS")
    print("="*50)

    print(f"\n🏟️  Venue : {venue}")
    print(f"\n📈 OVERALL WIN RATES")
    print(f"   {team1:35s}: {round(team1_winrate*100,1)}%")
    print(f"   {team2:35s}: {round(team2_winrate*100,1)}%")

    print(f"\n⚔️  HEAD TO HEAD (last {h2h_total} matches)")
    print(f"   {team1:35s}: {h2h_t1_wins} wins")
    print(f"   {team2:35s}: {h2h_total - h2h_t1_wins} wins")

    print(f"\n🔥 RECENT FORM (last 5 matches)")
    print(f"   {team1:35s}: {recent_w1}/{recent_m1} wins")
    print(f"   {team2:35s}: {recent_w2}/{recent_m2} wins")

    print(f"\n🏟️  VENUE WIN RATES")
    print(f"   {team1:35s}: {round(venue_wr_t1*100,1)}%")
    print(f"   {team2:35s}: {round(venue_wr_t2*100,1)}%")

    print("\n" + "="*50)
    print("           🎯 PREDICTION")
    print("="*50)
    print(f"\n   {team1:35s}: {team1_prob}%")
    print(f"   {team2:35s}: {team2_prob}%")
    print(f"\n🏆 PREDICTED WINNER: {predicted}")
    print("\n" + "="*50)

    # Play again?
    again = input("\nPredict another match? (y/n): ").strip().lower()
    if again == 'y':
        predict()

# ── Run ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    predict()