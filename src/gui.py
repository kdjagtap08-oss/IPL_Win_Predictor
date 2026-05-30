import tkinter as tk
from tkinter import ttk
import pandas as pd
import pickle
import threading
import math

with open("ipl_model.pkl", "rb") as f:
    model = pickle.load(f)

matches     = pd.read_csv("../data/matches_clean.csv")
matches_raw = pd.read_csv("../data/matches.csv")

ALL_TEAMS = sorted([
    'Chennai Super Kings','Delhi Capitals','Gujarat Titans',
    'Kolkata Knight Riders','Lucknow Super Giants','Mumbai Indians',
    'Punjab Kings','Rajasthan Royals','Royal Challengers Bengaluru',
    'Sunrisers Hyderabad',
])
VENUES = sorted(matches['venue'].unique().tolist())

TEAM_COLORS = {
    'Chennai Super Kings':       '#f5a623',
    'Delhi Capitals':            '#004c93',
    'Gujarat Titans':            '#1c4b7a',
    'Kolkata Knight Riders':     '#3a1f6e',
    'Lucknow Super Giants':      '#a0c4f8',
    'Mumbai Indians':            '#005da0',
    'Punjab Kings':              '#d71920',
    'Rajasthan Royals':          '#254aa5',
    'Royal Challengers Bengaluru':'#cc0000',
    'Sunrisers Hyderabad':       '#f7a721',
}

BG      = "#07090f"
SURF    = "#0f1219"
SURF2   = "#161b26"
SURF3   = "#1c2333"
GOLD    = "#f0b429"
GOLD2   = "#ffd166"
BLUE    = "#4f8ef7"
TEXT    = "#e8eaf0"
MUTED   = "#5a6278"
BORDER  = "#1e2438"
GREEN   = "#22c55e"
RED     = "#ef4444"
ACCENT  = "#7c6af7"

def get_winrate(team, past):
    m = past[(past['team1']==team)|(past['team2']==team)]
    w = past[past['winner']==team]
    return len(w)/len(m) if len(m)>0 else 0.5

def get_h2h(team1, team2, past):
    h2h = past[
        ((past['team1']==team1)&(past['team2']==team2))|
        ((past['team1']==team2)&(past['team2']==team1))
    ]
    wins = h2h[h2h['winner']==team1]
    return (len(wins)/len(h2h) if len(h2h)>0 else 0.5), len(h2h), len(wins)

def get_recent_form(team, past, n=5):
    recent = past[(past['team1']==team)|(past['team2']==team)].tail(n)
    wins   = recent[recent['winner']==team]
    return len(wins), len(recent)

def get_venue_winrate(team, venue, past):
    m = past[((past['team1']==team)|(past['team2']==team))&(past['venue']==venue)]
    w = past[(past['winner']==team)&(past['venue']==venue)]
    return len(w)/len(m) if len(m)>0 else 0.5

def get_toss_win_rate(team, past):
    m = past[(past['team1']==team)|(past['team2']==team)]
    w = past[past['toss_winner']==team]
    return len(w)/len(m) if len(m)>0 else 0.5

def get_season_wins(team, past):
    seasons = sorted(past['season'].unique())[-3:]
    result  = []
    for s in seasons:
        sm = past[((past['team1']==team)|(past['team2']==team))&(past['season']==s)]
        sw = past[(past['winner']==team)&(past['season']==s)]
        result.append((str(s), len(sw), len(sm)))
    return result

def get_bat_field_winrate(team, past):
    bat_matches   = past[(past['toss_winner']==team)&(past['toss_decision']=='bat')]
    bat_wins      = bat_matches[bat_matches['winner']==team]
    field_matches = past[(past['toss_winner']==team)&(past['toss_decision']=='field')]
    field_wins    = field_matches[field_matches['winner']==team]
    bwr = len(bat_wins)/len(bat_matches)     if len(bat_matches)>0   else 0.5
    fwr = len(field_wins)/len(field_matches) if len(field_matches)>0 else 0.5
    return round(bwr*100,1), round(fwr*100,1)

def get_biggest_win_margin(team, past):
    won = matches_raw[matches_raw['winner']==team].copy()
    if len(won)==0: return "N/A"
    parts = []
    runs_wins = won[won['result']=='runs'].dropna(subset=['result_margin'])
    wkts_wins = won[won['result']=='wickets'].dropna(subset=['result_margin'])
    if len(runs_wins)>0:
        best = runs_wins.loc[runs_wins['result_margin'].idxmax()]
        parts.append(f"{int(best['result_margin'])} runs")
    if len(wkts_wins)>0:
        best = wkts_wins.loc[wkts_wins['result_margin'].idxmax()]
        parts.append(f"{int(best['result_margin'])} wkts")
    return " / ".join(parts) if parts else "N/A"

def run_prediction(team1, team2, venue, toss_winner, toss_decision):
    past = matches.copy()
    toss_won_by_team1 = 1 if toss_winner==team1 else 0
    toss_bat          = 1 if toss_decision=="Bat first" else 0
    team1_winrate     = get_winrate(team1, past)
    team2_winrate     = get_winrate(team2, past)
    h2h_rate,h2h_total,h2h_t1_wins = get_h2h(team1,team2,past)
    venue_wr_t1       = get_venue_winrate(team1,venue,past)
    venue_wr_t2       = get_venue_winrate(team2,venue,past)
    recent_w1,recent_m1 = get_recent_form(team1,past)
    recent_w2,recent_m2 = get_recent_form(team2,past)
    recent_form_t1    = recent_w1/recent_m1 if recent_m1>0 else 0.5
    recent_form_t2    = recent_w2/recent_m2 if recent_m2>0 else 0.5
    winrate_diff      = round(team1_winrate-team2_winrate,4)

    features = pd.DataFrame([{
        'toss_won_by_team1':toss_won_by_team1,'toss_bat':toss_bat,
        'team1_winrate':team1_winrate,'team2_winrate':team2_winrate,
        'h2h_winrate':h2h_rate,'venue_winrate_t1':venue_wr_t1,
        'venue_winrate_t2':venue_wr_t2,'recent_form_t1':recent_form_t1,
        'recent_form_t2':recent_form_t2,'winrate_diff':winrate_diff,
    }])

    prob       = model.predict_proba(features)[0]
    team1_prob = round(prob[1]*100,1)
    team2_prob = round(prob[0]*100,1)
    predicted  = team1 if team1_prob>team2_prob else team2

    toss_wr_t1 = get_toss_win_rate(team1,past)
    toss_wr_t2 = get_toss_win_rate(team2,past)
    t1_bat_wr,t1_fld_wr = get_bat_field_winrate(team1,past)
    t2_bat_wr,t2_fld_wr = get_bat_field_winrate(team2,past)
    t1_seasons = get_season_wins(team1,past)
    t2_seasons = get_season_wins(team2,past)
    t1_bigwin  = get_biggest_win_margin(team1,past)
    t2_bigwin  = get_biggest_win_margin(team2,past)

    total_t1 = len(past[(past['team1']==team1)|(past['team2']==team1)])
    total_t2 = len(past[(past['team1']==team2)|(past['team2']==team2)])
    wins_t1  = len(past[past['winner']==team1])
    wins_t2  = len(past[past['winner']==team2])

    return {
        "predicted_winner":predicted,
        "team1":team1,"team2":team2,"venue":venue,
        "team1_prob":team1_prob,"team2_prob":team2_prob,
        "team1_winrate":round(team1_winrate*100,1),
        "team2_winrate":round(team2_winrate*100,1),
        "h2h_total":h2h_total,
        "h2h_t1_wins":h2h_t1_wins,
        "h2h_t2_wins":h2h_total-h2h_t1_wins,
        "recent_w1":recent_w1,"recent_m1":recent_m1,
        "recent_w2":recent_w2,"recent_m2":recent_m2,
        "venue_wr_t1":round(venue_wr_t1*100,1),
        "venue_wr_t2":round(venue_wr_t2*100,1),
        "toss_wr_t1":round(toss_wr_t1*100,1),
        "toss_wr_t2":round(toss_wr_t2*100,1),
        "t1_bat_wr":t1_bat_wr,"t1_fld_wr":t1_fld_wr,
        "t2_bat_wr":t2_bat_wr,"t2_fld_wr":t2_fld_wr,
        "t1_seasons":t1_seasons,"t2_seasons":t2_seasons,
        "t1_bigwin":t1_bigwin,"t2_bigwin":t2_bigwin,
        "total_t1":total_t1,"total_t2":total_t2,
        "wins_t1":wins_t1,"wins_t2":wins_t2,
    }

class AnimatedCanvas(tk.Canvas):
    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self._dots = []
        self._animate_dots()

    def _animate_dots(self):
        self.delete("dot")
        w,h = self.winfo_width() or 900, self.winfo_height() or 60
        import time
        t = time.time()
        for i in range(12):
            x = (i*80 + t*20) % (w+40) - 20
            y = h/2 + math.sin(t*2+i)*8
            r = 2
            self.create_oval(x-r,y-r,x+r,y+r,fill=MUTED,outline="",tags="dot")
        self.after(50, self._animate_dots)

class IPLApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("IPL Match Predictor")
        self.geometry("920x900")
        self.minsize(920,900)
        self.configure(bg=BG)

        self._setup_styles()
        self._build_header()
        self._build_form()
        self._build_results()

    def _setup_styles(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TCombobox",
            fieldbackground=SURF2,background=SURF2,
            foreground=TEXT,arrowcolor=MUTED,
            selectbackground=SURF2,selectforeground=TEXT,
            borderwidth=0,relief="flat",padding=8,font=("Helvetica",11)
        )
        s.map("TCombobox",
            fieldbackground=[("readonly",SURF2)],
            foreground=[("readonly",TEXT)],
            selectbackground=[("readonly",SURF2)],
        )

    # ── Header ─────────────────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self, bg=SURF, height=100)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        inner = tk.Frame(hdr, bg=SURF)
        inner.place(relx=0.5, rely=0.5, anchor="center")

        tk.Label(inner, text="INDIAN PREMIER LEAGUE", bg=SURF, fg=MUTED,
                 font=("Courier",9,"bold")).pack()
        tk.Label(inner, text="MATCH PREDICTOR", bg=SURF, fg=GOLD,
                 font=("Helvetica",28,"bold")).pack()
        tk.Label(inner, text="AI-powered win probability engine", bg=SURF, fg=MUTED,
                 font=("Helvetica",10)).pack()

        # gold line
        tk.Frame(self, bg=GOLD, height=2).pack(fill="x")

    # ── Form ───────────────────────────────────────────────────────────
    def _build_form(self):
        self.form_frame = tk.Frame(self, bg=BG)
        self.form_frame.pack(fill="both", expand=True)

        canvas = tk.Canvas(self.form_frame, bg=BG, highlightthickness=0)
        scroll = ttk.Scrollbar(self.form_frame, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        self.form_inner = tk.Frame(canvas, bg=BG)
        win_id = canvas.create_window((0,0), window=self.form_inner, anchor="nw")

        def on_config(e):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfig(win_id, width=canvas.winfo_width())
        self.form_inner.bind("<Configure>", on_config)
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width))
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(-1*(e.delta//120),"units"))
        canvas.bind_all("<Button-4>", lambda e: canvas.yview_scroll(-1,"units"))
        canvas.bind_all("<Button-5>", lambda e: canvas.yview_scroll(1,"units"))

        wrap = tk.Frame(self.form_inner, bg=BG)
        wrap.pack(fill="both", expand=True, padx=40, pady=30)

        # ── Teams ──────────────────────────────────────────────────────
        self._section(wrap, "SELECT TEAMS")
        teams_card = self._card(wrap)
        teams_inner = tk.Frame(teams_card, bg=SURF)
        teams_inner.pack(fill="x", padx=24, pady=20)

        for i, (label, attr) in enumerate([("TEAM 1","team1_var"),("TEAM 2","team2_var")]):
            col = tk.Frame(teams_inner, bg=SURF)
            col.grid(row=0, column=i*2, sticky="nsew", padx=(0,10 if i==0 else 0))
            teams_inner.columnconfigure(i*2, weight=1)
            tk.Label(col, text=label, bg=SURF, fg=MUTED,
                     font=("Helvetica",9,"bold")).pack(anchor="w", pady=(0,6))
            var = tk.StringVar()
            setattr(self, attr, var)
            cb = ttk.Combobox(col, textvariable=var, values=ALL_TEAMS,
                              state="readonly", font=("Helvetica",11))
            cb.pack(fill="x", ipady=4)
            cb.bind("<<ComboboxSelected>>", self._on_team_change)

            # color strip
            strip = tk.Frame(col, bg=BORDER, height=4)
            strip.pack(fill="x", pady=(4,0))
            setattr(self, f"strip_{label.replace(' ','').lower()}", strip)

        # VS label
        vs = tk.Label(teams_inner, text="VS", bg=SURF, fg=GOLD,
                      font=("Helvetica",20,"bold"))
        vs.grid(row=0, column=1, padx=20)

        # team color indicators
        self.t1_color = tk.Frame(teams_inner, bg=BORDER, height=5)
        self.t1_color.grid(row=1, column=0, sticky="ew", pady=(8,0))
        self.t2_color = tk.Frame(teams_inner, bg=BORDER, height=5)
        self.t2_color.grid(row=1, column=2, sticky="ew", pady=(8,0))

        # ── Venue ──────────────────────────────────────────────────────
        self._section(wrap, "VENUE")
        venue_card = self._card(wrap)
        venue_inner = tk.Frame(venue_card, bg=SURF)
        venue_inner.pack(fill="x", padx=24, pady=20)
        tk.Label(venue_inner, text="SELECT STADIUM", bg=SURF, fg=MUTED,
                 font=("Helvetica",9,"bold")).pack(anchor="w", pady=(0,6))
        self.venue_var = tk.StringVar()
        ttk.Combobox(venue_inner, textvariable=self.venue_var, values=VENUES,
                     state="readonly", font=("Helvetica",11)).pack(fill="x", ipady=4)

        # ── Toss ───────────────────────────────────────────────────────
        self._section(wrap, "TOSS DETAILS")
        toss_card = self._card(wrap)
        toss_inner = tk.Frame(toss_card, bg=SURF)
        toss_inner.pack(fill="x", padx=24, pady=20)

        tk.Label(toss_inner, text="TOSS WON BY", bg=SURF, fg=MUTED,
                 font=("Helvetica",9,"bold")).pack(anchor="w", pady=(0,8))

        self.toss_winner_var = tk.StringVar()
        tw_row = tk.Frame(toss_inner, bg=SURF)
        tw_row.pack(fill="x", pady=(0,16))

        self.tw1_label_var = tk.StringVar(value="Team 1")
        self.tw2_label_var = tk.StringVar(value="Team 2")
        self._radio_btn(tw_row, self.tw1_label_var, self.toss_winner_var, "team1").pack(side="left", padx=(0,10))
        self._radio_btn(tw_row, self.tw2_label_var, self.toss_winner_var, "team2").pack(side="left")

        tk.Label(toss_inner, text="ELECTED TO", bg=SURF, fg=MUTED,
                 font=("Helvetica",9,"bold")).pack(anchor="w", pady=(0,8))
        self.toss_decision_var = tk.StringVar()
        td_row = tk.Frame(toss_inner, bg=SURF)
        td_row.pack(fill="x")
        for val,lbl in [("Bat first","Bat first"),("Field first","Field first")]:
            self._radio_btn(td_row, tk.StringVar(value=lbl), self.toss_decision_var, val).pack(side="left", padx=(0,10))

        # ── Error + Button ─────────────────────────────────────────────
        self.err_lbl = tk.Label(wrap, text="", bg=BG, fg="#fca5a5",
                                font=("Helvetica",10))
        self.err_lbl.pack(pady=(8,0))

        self.predict_btn = tk.Button(
            wrap, text="PREDICT WINNER",
            bg=GOLD, fg="#07090f",
            font=("Helvetica",14,"bold"),
            relief="flat", bd=0, cursor="hand2",
            activebackground=GOLD2, activeforeground=BG,
            pady=16, command=self._on_predict
        )
        self.predict_btn.pack(fill="x", pady=(14,0))

    def _radio_btn(self, parent, textvar, variable, value):
        frame = tk.Frame(parent, bg=SURF2,
                         highlightbackground=BORDER, highlightthickness=1)
        rb = tk.Radiobutton(frame, textvariable=textvar,
                            variable=variable, value=value,
                            bg=SURF2, fg=TEXT, selectcolor=SURF2,
                            activebackground=SURF2, activeforeground=GOLD,
                            font=("Helvetica",11), relief="flat",
                            indicatoron=1, padx=16, pady=10, cursor="hand2",
                            command=lambda: self._highlight_radio(frame, variable, value))
        rb.pack()
        variable.trace_add("write", lambda *a: self._highlight_radio(frame, variable, value))
        return frame

    def _highlight_radio(self, frame, variable, value):
        pass

    # ── Results ────────────────────────────────────────────────────────
    def _build_results(self):
        self.results_frame = tk.Frame(self, bg=BG)

        canvas = tk.Canvas(self.results_frame, bg=BG, highlightthickness=0)
        scroll = ttk.Scrollbar(self.results_frame, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        self.res_inner = tk.Frame(canvas, bg=BG)
        win_id = canvas.create_window((0,0), window=self.res_inner, anchor="nw")

        def on_cfg(e):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfig(win_id, width=canvas.winfo_width())
        self.res_inner.bind("<Configure>", on_cfg)
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width))
        canvas.bind_all("<Button-4>", lambda e: canvas.yview_scroll(-1,"units"))
        canvas.bind_all("<Button-5>", lambda e: canvas.yview_scroll(1,"units"))

    def _populate_results(self, d):
        for w in self.res_inner.winfo_children():
            w.destroy()

        wrap = tk.Frame(self.res_inner, bg=BG)
        wrap.pack(fill="both", expand=True, padx=40, pady=30)

        t1c = TEAM_COLORS.get(d['team1'], GOLD)
        t2c = TEAM_COLORS.get(d['team2'], BLUE)

        # ── Winner banner ──────────────────────────────────────────────
        banner = tk.Frame(wrap, bg=SURF,
                          highlightbackground=GOLD, highlightthickness=1)
        banner.pack(fill="x", pady=(0,20))

        top_strip = tk.Frame(banner, height=6, bg=TEAM_COLORS.get(d['predicted_winner'],GOLD))
        top_strip.pack(fill="x")

        tk.Label(banner, text="PREDICTED WINNER", bg=SURF, fg=MUTED,
                 font=("Courier",10,"bold")).pack(pady=(16,4))
        tk.Label(banner, text=d['predicted_winner'], bg=SURF,
                 fg=TEAM_COLORS.get(d['predicted_winner'],GOLD),
                 font=("Helvetica",30,"bold")).pack()
        win_prob = d['team1_prob'] if d['predicted_winner']==d['team1'] else d['team2_prob']
        tk.Label(banner, text=f"{win_prob}% probability of winning",
                 bg=SURF, fg=MUTED, font=("Helvetica",11)).pack(pady=(4,16))

        # ── Probability bar ────────────────────────────────────────────
        self._section(wrap, "WIN PROBABILITY")
        prob_card = self._card(wrap)
        prob_inner = tk.Frame(prob_card, bg=SURF)
        prob_inner.pack(fill="x", padx=24, pady=20)

        self._prob_row(prob_inner, d['team1'], d['team1_prob'], t1c, True)

        bar_bg = tk.Frame(prob_inner, bg=SURF3, height=14)
        bar_bg.pack(fill="x", pady=10)
        bar_bg.update_idletasks()
        bar_bg.bind("<Configure>", lambda e, d=d, t1c=t1c, t2c=t2c:
                    self._draw_bar(e.widget, d['team1_prob'], t1c, t2c))

        self._prob_row(prob_inner, d['team2'], d['team2_prob'], t2c, False)

        # ── Head to head ───────────────────────────────────────────────
        self._section(wrap, "HEAD TO HEAD RECORD")
        h2h_card = self._card(wrap)
        h2h_inner = tk.Frame(h2h_card, bg=SURF)
        h2h_inner.pack(fill="x", padx=24, pady=20)

        h2h_row = tk.Frame(h2h_inner, bg=SURF)
        h2h_row.pack()

        # Team 1 wins circle
        self._big_circle(h2h_row, str(d['h2h_t1_wins']), d['team1'], t1c)

        mid = tk.Frame(h2h_row, bg=SURF)
        mid.pack(side="left", padx=24)
        tk.Label(mid, text=f"of {d['h2h_total']} matches", bg=SURF, fg=MUTED,
                 font=("Helvetica",11)).pack()
        tk.Label(mid, text="played", bg=SURF, fg=MUTED,
                 font=("Helvetica",10)).pack()

        self._big_circle(h2h_row, str(d['h2h_t2_wins']), d['team2'], t2c)

        # ── Comparison table ───────────────────────────────────────────
        self._section(wrap, "FULL COMPARISON")
        comp_card = self._card(wrap)
        comp_inner = tk.Frame(comp_card, bg=SURF)
        comp_inner.pack(fill="x", padx=24, pady=20)

        headers = ["STAT", d['team1'], d['team2']]
        col_widths = [220, 160, 160]

        # header row
        hdr_row = tk.Frame(comp_inner, bg=SURF3)
        hdr_row.pack(fill="x", pady=(0,2))
        for i,(h,w) in enumerate(zip(headers,col_widths)):
            fg = TEXT if i==0 else (t1c if i==1 else t2c)
            tk.Label(hdr_row, text=h, bg=SURF3, fg=fg,
                     font=("Helvetica",10,"bold"),
                     width=w//8, anchor="center").pack(side="left", padx=4, pady=8)

        rows = [
            ("Total Matches Played",      str(d['total_t1']),               str(d['total_t2'])),
            ("Total Wins",                str(d['wins_t1']),                 str(d['wins_t2'])),
            ("Overall Win Rate",          f"{d['team1_winrate']}%",          f"{d['team2_winrate']}%"),
            ("Recent Form (last 5)",      f"{d['recent_w1']}/{d['recent_m1']} wins", f"{d['recent_w2']}/{d['recent_m2']} wins"),
            ("Venue Win Rate",            f"{d['venue_wr_t1']}%",            f"{d['venue_wr_t2']}%"),
            ("Toss Win Rate",             f"{d['toss_wr_t1']}%",             f"{d['toss_wr_t2']}%"),
            ("Win % when Batting first",  f"{d['t1_bat_wr']}%",              f"{d['t2_bat_wr']}%"),
            ("Win % when Fielding first", f"{d['t1_fld_wr']}%",              f"{d['t2_fld_wr']}%"),
            ("Biggest Win (Runs/Wkts)",   d['t1_bigwin'],                    d['t2_bigwin']),
        ]

        for idx,(stat,v1,v2) in enumerate(rows):
            row_bg = SURF if idx%2==0 else SURF2
            rw = tk.Frame(comp_inner, bg=row_bg)
            rw.pack(fill="x")

            tk.Label(rw, text=stat, bg=row_bg, fg=MUTED,
                     font=("Helvetica",10), width=col_widths[0]//8,
                     anchor="w").pack(side="left", padx=(8,4), pady=7)

            # highlight winner of each stat
            try:
                n1 = float(v1.replace('%','').replace(' wins','').split('/')[0])
                n2 = float(v2.replace('%','').replace(' wins','').split('/')[0])
                v1_bold = "bold" if n1>=n2 else ""
                v2_bold = "bold" if n2>=n1 else ""
            except:
                v1_bold = v2_bold = ""

            tk.Label(rw, text=v1, bg=row_bg,
                     fg=t1c if v1_bold else TEXT,
                     font=("Helvetica",10,v1_bold) if v1_bold else ("Helvetica",10),
                     width=col_widths[1]//8, anchor="center").pack(side="left", padx=4, pady=7)
            tk.Label(rw, text=v2, bg=row_bg,
                     fg=t2c if v2_bold else TEXT,
                     font=("Helvetica",10,v2_bold) if v2_bold else ("Helvetica",10),
                     width=col_widths[2]//8, anchor="center").pack(side="left", padx=4, pady=7)

        # ── Season performance ─────────────────────────────────────────
        self._section(wrap, "LAST 3 SEASONS PERFORMANCE")
        seas_card = self._card(wrap)
        seas_inner = tk.Frame(seas_card, bg=SURF)
        seas_inner.pack(fill="x", padx=24, pady=20)

        seas_row = tk.Frame(seas_inner, bg=SURF)
        seas_row.pack(fill="x")

        for i, (s1,s2) in enumerate(zip(d['t1_seasons'], d['t2_seasons'])):
            col = tk.Frame(seas_row, bg=SURF2,
                           highlightbackground=BORDER, highlightthickness=1)
            col.pack(side="left", expand=True, fill="both", padx=(0,8 if i<2 else 0), pady=4)
            tk.Label(col, text=s1[0], bg=SURF2, fg=GOLD,
                     font=("Helvetica",11,"bold")).pack(pady=(12,4))
            tk.Label(col, text=f"{s1[1]}/{s1[2]}", bg=SURF2, fg=t1c,
                     font=("Helvetica",15,"bold")).pack()
            tk.Label(col, text=d['team1'].split()[0], bg=SURF2, fg=MUTED,
                     font=("Helvetica",9)).pack()
            tk.Frame(col, bg=BORDER, height=1).pack(fill="x", pady=8)
            tk.Label(col, text=f"{s2[1]}/{s2[2]}", bg=SURF2, fg=t2c,
                     font=("Helvetica",15,"bold")).pack()
            tk.Label(col, text=d['team2'].split()[0], bg=SURF2, fg=MUTED,
                     font=("Helvetica",9)).pack(pady=(0,12))

        # ── Venue info ─────────────────────────────────────────────────
        self._section(wrap, "VENUE ANALYSIS")
        ven_card = self._card(wrap)
        ven_inner = tk.Frame(ven_card, bg=SURF)
        ven_inner.pack(fill="x", padx=24, pady=20)
        tk.Label(ven_inner, text=d['venue'], bg=SURF, fg=TEXT,
                 font=("Helvetica",13,"bold")).pack(anchor="w", pady=(0,12))

        ven_cols = tk.Frame(ven_inner, bg=SURF)
        ven_cols.pack(fill="x")
        for team, wr, color in [(d['team1'],d['venue_wr_t1'],t1c),(d['team2'],d['venue_wr_t2'],t2c)]:
            box = tk.Frame(ven_cols, bg=SURF2,
                           highlightbackground=BORDER, highlightthickness=1)
            box.pack(side="left", expand=True, fill="both", padx=(0,8))
            tk.Label(box, text=team, bg=SURF2, fg=MUTED,
                     font=("Helvetica",9)).pack(pady=(10,4), padx=12, anchor="w")
            tk.Label(box, text=f"{wr}%", bg=SURF2, fg=color,
                     font=("Helvetica",22,"bold")).pack(padx=12, anchor="w")
            tk.Label(box, text="win rate at this venue", bg=SURF2, fg=MUTED,
                     font=("Helvetica",9)).pack(padx=12, pady=(0,10), anchor="w")

        # ── Reset ──────────────────────────────────────────────────────
        tk.Button(
            wrap, text="Predict Another Match",
            bg=SURF, fg=MUTED,
            font=("Helvetica",12), relief="flat", bd=1,
            cursor="hand2", activebackground=SURF2, activeforeground=TEXT,
            pady=14, command=self._reset
        ).pack(fill="x", pady=(20,0))

    def _prob_row(self, parent, name, pct, color, left):
        row = tk.Frame(parent, bg=SURF)
        row.pack(fill="x")
        anchor = "w" if left else "e"
        tk.Label(row, text=name, bg=SURF, fg=color,
                 font=("Helvetica",11,"bold"), anchor=anchor).pack(side="left" if left else "right")
        tk.Label(row, text=f"{pct}%", bg=SURF, fg=color,
                 font=("Helvetica",14,"bold")).pack(side="right" if left else "left")

    def _draw_bar(self, widget, t1_prob, t1c, t2c):
        w = widget.winfo_width()
        h = widget.winfo_height()
        if w < 2: return
        widget.configure(bg=SURF3)
        split = int(w * t1_prob / 100)
        # create colored frames inside
        for child in widget.winfo_children():
            child.destroy()
        left = tk.Frame(widget, bg=t1c, width=split, height=h)
        left.place(x=0, y=0)
        right = tk.Frame(widget, bg=t2c, width=w-split, height=h)
        right.place(x=split, y=0)

    def _big_circle(self, parent, number, team_name, color):
        frame = tk.Frame(parent, bg=SURF)
        frame.pack(side="left")
        c = tk.Canvas(frame, width=100, height=100, bg=SURF, highlightthickness=0)
        c.pack()
        c.create_oval(10,10,90,90, outline=color, width=3, fill=SURF2)
        c.create_text(50,44, text=number, fill=color, font=("Helvetica",26,"bold"))
        c.create_text(50,66, text="WINS", fill=MUTED, font=("Helvetica",8))
        tk.Label(frame, text=team_name.split()[0], bg=SURF, fg=color,
                 font=("Helvetica",10,"bold")).pack()

    def _section(self, parent, text):
        row = tk.Frame(parent, bg=BG)
        row.pack(fill="x", pady=(16,6))
        tk.Frame(row, bg=GOLD, width=3, height=16).pack(side="left")
        tk.Label(row, text=f"  {text}", bg=BG, fg=TEXT,
                 font=("Helvetica",11,"bold")).pack(side="left")

    def _card(self, parent):
        f = tk.Frame(parent, bg=SURF,
                     highlightbackground=BORDER, highlightthickness=1)
        f.pack(fill="x")
        return f

    def _on_team_change(self, _=None):
        t1 = self.team1_var.get() or "Team 1"
        t2 = self.team2_var.get() or "Team 2"
        self.tw1_label_var.set(t1)
        self.tw2_label_var.set(t2)
        self.t1_color.configure(bg=TEAM_COLORS.get(t1, BORDER))
        self.t2_color.configure(bg=TEAM_COLORS.get(t2, BORDER))

    def _on_predict(self):
        self.err_lbl.config(text="")
        t1  = self.team1_var.get()
        t2  = self.team2_var.get()
        ven = self.venue_var.get()
        tw  = self.toss_winner_var.get()
        td  = self.toss_decision_var.get()

        if not t1 or not t2:       return self.err_lbl.config(text="Please select both teams.")
        if t1==t2:                 return self.err_lbl.config(text="Please select two different teams.")
        if not ven:                return self.err_lbl.config(text="Please select a venue.")
        if not tw:                 return self.err_lbl.config(text="Please select toss winner.")
        if not td:                 return self.err_lbl.config(text="Please select toss decision.")

        toss_winner = t1 if tw=="team1" else t2
        self.predict_btn.config(state="disabled", text="Analyzing...")

        def worker():
            result = run_prediction(t1,t2,ven,toss_winner,td)
            self.after(0, lambda: self._show_results(result))

        threading.Thread(target=worker, daemon=True).start()

    def _show_results(self, d):
        self.predict_btn.config(state="normal", text="PREDICT WINNER")
        self._populate_results(d)
        self.form_frame.pack_forget()
        self.results_frame.pack(fill="both", expand=True)

    def _reset(self):
        self.results_frame.pack_forget()
        self.form_frame.pack(fill="both", expand=True)
        self.team1_var.set("")
        self.team2_var.set("")
        self.venue_var.set("")
        self.toss_winner_var.set("")
        self.toss_decision_var.set("")
        self.tw1_label_var.set("Team 1")
        self.tw2_label_var.set("Team 2")
        self.t1_color.configure(bg=BORDER)
        self.t2_color.configure(bg=BORDER)

if __name__=="__main__":
    app = IPLApp()
    app.mainloop()