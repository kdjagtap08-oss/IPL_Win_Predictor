from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import pickle
import os

app = Flask(__name__)
CORS(app)

with open("ipl_model.pkl", "rb") as f:
    model = pickle.load(f)

matches = pd.read_csv("data/matches_clean.csv")

ALL_TEAMS = sorted([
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

def get_winrate(team, past):
    m = past[(past['team1'] == team) | (past['team2'] == team)]
    w = past[past['winner'] == team]
    return len(w) / len(m) if len(m) > 0 else 0.5

def get_h2h(team1, team2, past):
    h2h = past[
        ((past['team1'] == team1) & (past['team2'] == team2)) |
        ((past['team1'] == team2) & (past['team2'] == team1))
    ]
    wins = h2h[h2h['winner'] == team1]
    return (len(wins) / len(h2h) if len(h2h) > 0 else 0.5), len(h2h), len(wins)

def get_recent_form(team, past, n=5):
    recent = past[(past['team1'] == team) | (past['team2'] == team)].tail(n)
    wins = recent[recent['winner'] == team]
    return len(wins), len(recent)

def get_venue_winrate(team, venue, past):
    m = past[((past['team1'] == team) | (past['team2'] == team)) & (past['venue'] == venue)]
    w = past[(past['winner'] == team) & (past['venue'] == venue)]
    return len(w) / len(m) if len(m) > 0 else 0.5

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/api/teams")
def teams():
    return jsonify(ALL_TEAMS)

@app.route("/api/venues")
def venues():
    v = sorted(matches['venue'].unique().tolist())
    return jsonify(v)

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.json
    team1 = data["team1"]
    team2 = data["team2"]
    venue = data["venue"]
    toss_won_by_team1 = int(data["toss_winner"] == team1)
    toss_bat = int(data["toss_decision"] == "bat")

    past = matches.copy()

    team1_winrate = get_winrate(team1, past)
    team2_winrate = get_winrate(team2, past)
    h2h_rate, h2h_total, h2h_t1_wins = get_h2h(team1, team2, past)
    venue_wr_t1 = get_venue_winrate(team1, venue, past)
    venue_wr_t2 = get_venue_winrate(team2, venue, past)
    recent_w1, recent_m1 = get_recent_form(team1, past)
    recent_w2, recent_m2 = get_recent_form(team2, past)
    recent_form_t1 = recent_w1 / recent_m1 if recent_m1 > 0 else 0.5
    recent_form_t2 = recent_w2 / recent_m2 if recent_m2 > 0 else 0.5
    winrate_diff = round(team1_winrate - team2_winrate, 4)

    features = pd.DataFrame([{
        'toss_won_by_team1': toss_won_by_team1,
        'toss_bat': toss_bat,
        'team1_winrate': team1_winrate,
        'team2_winrate': team2_winrate,
        'h2h_winrate': h2h_rate,
        'venue_winrate_t1': venue_wr_t1,
        'venue_winrate_t2': venue_wr_t2,
        'recent_form_t1': recent_form_t1,
        'recent_form_t2': recent_form_t2,
        'winrate_diff': winrate_diff,
    }])

    prob = model.predict_proba(features)[0]
    team1_prob = round(prob[1] * 100, 1)
    team2_prob = round(prob[0] * 100, 1)
    predicted = team1 if team1_prob > team2_prob else team2

    return jsonify({
        "predicted_winner": predicted,
        "team1": team1,
        "team2": team2,
        "team1_prob": team1_prob,
        "team2_prob": team2_prob,
        "team1_winrate": round(team1_winrate * 100, 1),
        "team2_winrate": round(team2_winrate * 100, 1),
        "h2h_total": h2h_total,
        "h2h_t1_wins": h2h_t1_wins,
        "h2h_t2_wins": h2h_total - h2h_t1_wins,
        "recent_w1": recent_w1,
        "recent_m1": recent_m1,
        "recent_w2": recent_w2,
        "recent_m2": recent_m2,
        "venue_wr_t1": round(venue_wr_t1 * 100, 1),
        "venue_wr_t2": round(venue_wr_t2 * 100, 1),
        "venue": venue,
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
