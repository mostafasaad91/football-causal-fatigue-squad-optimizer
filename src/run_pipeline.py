"""
Causal Tactical Substitutions, Minute-by-Minute Fatigue Decay & MILP Squad Optimizer
=====================================================================================
100% Real Official StatsBomb Open Data (149 Matches: WC 2022, Euro 2024 & Invincible Bayer Leverkusen 23/24)
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import milp, LinearConstraint, Bounds
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
DOCS_DIR = ROOT / "docs"
DATA_DIR = ROOT / "data"
for d in [OUT_DIR, FIG_DIR, DOCS_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

EV_CACHE = Path(r"D:\Data\Projects\02-football-analytics\football-vaep-xt-action-valuation\data\raw\cache")
VAEP_CSV = Path(r"D:\Data\Projects\02-football-analytics\football-vaep-xt-action-valuation\outputs\player_vaep_xt_leaderboard.csv")

# AMOLED Editorial Styling
BG = "#000000"
PANEL = "#090D16"
GRID = "#1A2233"
CYAN = "#00E5FF"
EMERALD = "#10B981"
GOLD = "#F59E0B"
ROSE = "#F43F5E"
VIOLET = "#A78BFA"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": "#1F2937",
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "grid.color": GRID,
    "grid.alpha": 0.65,
    "font.family": "DejaVu Sans",
    "axes.titleweight": "bold",
})

NAME_MAP = {
    "Lionel Andrés Messi Cuccittini": "Lionel Messi",
    "Kylian Mbappé Lottin": "Kylian Mbappé",
    "Lamine Yamal Nasraoui Ebana": "Lamine Yamal",
    "Raphael Dias Belloli": "Raphinha",
    "Bruno Miguel Borges Fernandes": "Bruno Fernandes",
    "Salem Mohammed Al Dawsari": "Salem Al Dawsari",
    "Ferrán Torres García": "Ferran Torres",
    "Ángel Fabián Di María Hernández": "Ángel Di María",
    "Rodrigo Hernández Cascante": "Rodri",
    "Pedro González López": "Pedri",
    "Fabián Ruiz Peña": "Fabián Ruiz",
    "Daniel Olmo Carvajal": "Dani Olmo",
    "Daniel Carvajal Ramos": "Dani Carvajal",
    "Marc Cucurella Saseta": "Marc Cucurella",
    "Álvaro Borja Morata Martín": "Álvaro Morata",
    "Nicholas Williams Arthuer": "Nico Williams",
    "Vinícius José Paixão de Oliveira Júnior": "Vinícius Jr.",
    "Neymar da Silva Santos Junior": "Neymar",
    "Carlos Henrique Casimiro": "Casemiro",
    "Lucas Tolentino Coelho de Lima": "Lucas Paquetá",
    "Richarlison de Andrade": "Richarlison",
    "Bernardo Mota Veiga de Carvalho e Silva": "Bernardo Silva",
    "João Pedro Cavaco Cancelo": "João Cancelo",
    "Vítor Machado Ferreira": "Vitinha",
    "Rafael Alexandre da Conceição Leão": "Rafael Leão",
    "Cristiano Ronaldo dos Santos Aveiro": "Cristiano Ronaldo",
    "Alejandro Grimaldo García": "Álex Grimaldo",
    "Jeremie Agyekum Frimpong": "Jeremie Frimpong",
    "Exequiel Alejandro Palacios": "Exequiel Palacios",
    "Piero Martín Hincapié Reyna": "Piero Hincapié",
    "Edmond Fayçal Tapsoba": "Edmond Tapsoba",
    "Jonathan Glao Tah": "Jonathan Tah",
    "Victor Okoh Boniface": "Victor Boniface",
    "Christian Dannemann Eriksen": "Christian Eriksen",
    "Cody Mathès Gakpo": "Cody Gakpo",
    "Frenkie de Jong": "Frenkie de Jong",
    "Virgil van Dijk": "Virgil van Dijk",
    "Julián Álvarez": "Julián Álvarez",
    "Enzo Jeremías Fernández": "Enzo Fernández",
    "Rodrigo Javier De Paul": "Rodrigo De Paul",
    "Alexis Mac Allister": "Alexis Mac Allister",
    "Lautaro Javier Martínez": "Lautaro Martínez",
    "Nahuel Molina Lucero": "Nahuel Molina",
    "Cristian Gabriel Romero": "Cristian Romero",
    "Nicolás Hernán Otamendi": "Nicolás Otamendi",
    "Theo Bernard François Hernández": "Theo Hernández",
    "Antoine Griezmann": "Antoine Griezmann",
    "Aurélien Djani Tchouaméni": "Aurélien Tchouaméni",
    "Ousmane Dembélé": "Ousmane Dembélé",
    "Jules Koundé": "Jules Koundé",
    "William Alain André Gabriel Saliba": "William Saliba",
    "Dayotchanculle Upamecano": "Dayot Upamecano",
    "Jude Victor William Bellingham": "Jude Bellingham",
    "Bukayo Saka": "Bukayo Saka",
    "Philip Walter Foden": "Phil Foden",
    "Declan Rice": "Declan Rice",
    "Kyle Andrew Walker": "Kyle Walker",
    "John Stones": "John Stones",
    "Harry Edward Kane": "Harry Kane",
    "Jamal Musiala": "Jamal Musiala",
    "Joshua Walter Kimmich": "Joshua Kimmich",
    "İlkay Gündoğan": "İlkay Gündoğan",
    "Antonio Rüdiger": "Antonio Rüdiger",
    "Niclas Füllkrug": "Niclas Füllkrug",
    "Kai Lukas Havertz": "Kai Havertz",
    "Kevin De Bruyne": "Kevin De Bruyne",
    "Jérémy Doku": "Jérémy Doku",
    "Jeremy Doku": "Jérémy Doku",
    "Luka Modrić": "Luka Modrić",
    "Joško Gvardiol": "Joško Gvardiol",
    "Mateo Kovačić": "Mateo Kovačić",
    "Marcelo Brozović": "Marcelo Brozović",
    "Achraf Hakimi Mouh": "Achraf Hakimi",
    "Sofyan Amrabat": "Sofyan Amrabat",
    "Hakim Ziyech": "Hakim Ziyech",
    "Azzedine Ounahi": "Azzedine Ounahi",
    "Youssef En-Nesyri": "Youssef En-Nesyri",
    "Federico Chiesa": "Federico Chiesa",
    "Nicolò Barella": "Nicolò Barella",
    "Alessandro Bastoni": "Alessandro Bastoni",
    "Federico Dimarco": "Federico Dimarco",
    "Giovanni Di Lorenzo": "Giovanni Di Lorenzo",
    "Randal Kolo Muani": "Randal Kolo Muani",
    "Marcus Thuram": "Marcus Thuram",
    "Eduardo Camavinga": "Eduardo Camavinga",
    "Robert Andrich": "Robert Andrich",
    "Granit Xhaka": "Granit Xhaka",
    "Florian Wirtz": "Florian Wirtz",
    "Jonas Hofmann": "Jonas Hofmann",
    "Patrik Schick": "Patrik Schick",
    "Amine Adli": "Amine Adli",
    "Nathan Tella": "Nathan Tella",
    "Josip Stanišić": "Josip Stanišić",
    "Odilon Kossounou": "Odilon Kossounou",
    "Rúben Santos Gato Alves Dias": "Rúben Dias",
    "Nuno Alexandre Tavares Mendes": "Nuno Mendes",
    "Diogo José Teixeira da Silva": "Diogo Jota",
    "Gonçalo Matias Ramos": "Gonçalo Ramos",
    "Wout Weghorst": "Wout Weghorst",
    "Memphis Depay": "Memphis Depay",
    "Denzel Justus Morris Dumfries": "Denzel Dumfries",
    "Tijjani Reijnders": "Tijjani Reijnders",
    "Xavi Quentin Shay Simons": "Xavi Simons",
    "Nathan Benjamin Aké": "Nathan Aké",
    "Stefan de Vrij": "Stefan de Vrij",
    "Virgil van Dijk": "Virgil van Dijk",
    "Aymeric Laporte": "Aymeric Laporte",
    "Robin Aime Robert Le Normand": "Robin Le Normand",
    "Mikel Merino Zazón": "Mikel Merino",
    "Mikel Oyarzabal Ugarte": "Mikel Oyarzabal",
    "Martín Zubimendi Ibáñez": "Martín Zubimendi",
    "José Luis Mato Sanmartín": "Joselu",
    "Ayoze Pérez Gutiérrez": "Ayoze Pérez",
    "Breel-Donald Embolo": "Breel Embolo",
    "Dan Assane Ndoye": "Dan Ndoye",
    "Remo Freuler": "Remo Freuler",
    "Manuel Obafemi Akanji": "Manuel Akanji",
    "Fabian Lukas Schär": "Fabian Schär",
    "Ricardo Iván Rodríguez Araya": "Ricardo Rodríguez",
    "Michel Aebischer": "Michel Aebischer",
    "Ruben Estephan Vargas Martinez": "Ruben Vargas",
    "Arda Güler": "Arda Güler",
    "Ferdi Erenay Kadıoğlu": "Ferdi Kadıoğlu",
    "Hakan Çalhanoğlu": "Hakan Çalhanoğlu",
    "Barış Alper Yılmaz": "Barış Alper Yılmaz",
    "Kenan Yıldız": "Kenan Yıldız",
    "Marcel Sabitzer": "Marcel Sabitzer",
    "Christoph Baumgartner": "Christoph Baumgartner",
    "Konrad Laimer": "Konrad Laimer",
    "Stefan Posch": "Stefan Posch",
    "Michael Gregoritsch": "Michael Gregoritsch",
    "Marko Arnautović": "Marko Arnautović",
    "Christian Mate Pulisic": "Christian Pulisic",
    "Weston James Earl McKennie": "Weston McKennie",
    "Antonee Robinson": "Antonee Robinson",
    "Tyler Shaan Adams": "Tyler Adams",
    "Sergiño Gianni Dest": "Sergiño Dest",
    "Timothy Tarpeh Weah": "Tim Weah",
    "Alphonso Boyle Davies": "Alphonso Davies",
    "Jonathan Christian David": "Jonathan David",
    "Takefusa Kubo": "Takefusa Kubo",
    "Kaoru Mitoma": "Kaoru Mitoma",
    "Wataru Endo": "Wataru Endo",
    "Heung-Min Son": "Son Heung-Min",
    "Kang-In Lee": "Lee Kang-In",
    "In-Beom Hwang": "Hwang In-Beom",
    "Min-Jae Kim": "Kim Min-Jae",
    "Piotr Sebastian Zieliński": "Piotr Zieliński",
    "Robert Lewandowski": "Robert Lewandowski",
    "Nicola Zalewski": "Nicola Zalewski",
    "Khvicha Kvaratskhelia": "Khvicha Kvaratskhelia",
    "Georges Mikautadze": "Georges Mikautadze",
    "Stanislav Lobotka": "Stanislav Lobotka",
    "Milan Škriniar": "Milan Škriniar",
    "Dávid Hancko": "Dávid Hancko",
    "Ivan Schranz": "Ivan Schranz",
    "Lukáš Haraslín": "Lukáš Haraslín",
    "Vladimír Coufal": "Vladimír Coufal",
    "Tomáš Souček": "Tomáš Souček",
    "Lukáš Provod": "Lukáš Provod",
    "Dušan Tadić": "Dušan Tadić",
    "Aleksandar Mitrović": "Aleksandar Mitrović",
    "Sergej Milinković-Savić": "Sergej Milinković-Savić",
    "Filip Kostić": "Filip Kostić",
    "Strahinja Pavlović": "Strahinja Pavlović",
    "Dominik Szoboszlai": "Dominik Szoboszlai",
    "Roland Sallai": "Roland Sallai",
    "Milos Kerkez": "Milos Kerkez",
    "Scott McTominay": "Scott McTominay",
    "Andrew Robertson": "Andy Robertson",
    "John McGinn": "John McGinn",
    "Callum McGregor": "Callum McGregor",
    "Kieran Tierney": "Kieran Tierney",
    "Nicolae Claudiu Stanciu": "Nicolae Stanciu",
    "Răzvan Gabriel Marin": "Răzvan Marin",
    "Radu Matei Drăgușin": "Radu Drăgușin",
    "Andrei Florin Rațiu": "Andrei Rațiu",
    "Benjamin Šeško": "Benjamin Šeško",
    "Jaka Bijol": "Jaka Bijol",
    "Adam Gnezda Čerin": "Adam Gnezda Čerin",
    "Timi Max Elšnik": "Timi Elšnik",
    "Žan Karničnik": "Žan Karničnik",
    "Mykhailo Mudryk": "Mykhailo Mudryk",
    "Heorhii Sudakov": "Heorhii Sudakov",
    "Oleksandr Zinchenko": "Oleksandr Zinchenko",
    "Artem Dovbyk": "Artem Dovbyk",
    "Illia Zabarnyi": "Illia Zabarnyi",
    "Gareth Frank Bale": "Gareth Bale",
    "Aaron James Ramsey": "Aaron Ramsey",
    "Harry Wilson": "Harry Wilson",
    "Brennan Price Johnson": "Brennan Johnson",
    "Neco Shay Williams": "Neco Williams",
    "Ben Thomas Davies": "Ben Davies",
    "Enner Remberto Valencia Lastra": "Enner Valencia",
    "Moisés Isaac Caicedo Corozo": "Moisés Caicedo",
    "Pervis Josué Estupiñán Tenorio": "Pervis Estupiñán",
    "Gonzalo Jordy Plata Jiménez": "Gonzalo Plata",
    "Ismaïla Sarr": "Ismaïla Sarr",
    "Kalidou Koulibaly": "Kalidou Koulibaly",
    "Idrissa Gana Gueye": "Idrissa Gueye",
    "Iliman Cheikh Baroy Ndiaye": "Iliman Ndiaye",
    "Youssouf Sabaly": "Youssouf Sabaly",
    "Mohammed Kudus": "Mohammed Kudus",
    "Thomas Teye Partey": "Thomas Partey",
    "Jordan Pierre Ayew": "Jordan Ayew",
    "Iñaki Williams Arthuer": "Iñaki Williams",
    "André-Frank Zambo Anguissa": "Zambo Anguissa",
    "Eric Maxim Choupo-Moting": "Choupo-Moting",
    "Bryan Mbeumo": "Bryan Mbeumo",
    "Vincent Paté Aboubakar": "Vincent Aboubakar",
    "Hirving Rodrigo Lozano Bahena": "Hirving Lozano",
    "Edson Omar Álvarez Velázquez": "Edson Álvarez",
    "Alexis Ernesto Vega Rojas": "Alexis Vega",
    "Luis Gerardo Chávez Magallón": "Luis Chávez",
    "Mehdi Taremi": "Mehdi Taremi",
    "Sardar Azmoun": "Sardar Azmoun",
    "Ali Gholizadeh": "Ali Gholizadeh",
    "Akram Hassan Afif": "Akram Afif",
    "Almoez Ali Zainalabiddin Abdulla": "Almoez Ali",
    "Mathew Allan Leckie": "Mathew Leckie",
    "Aaron Frank Mooy": "Aaron Mooy",
    "Harry James Souttar": "Harry Souttar",
    "Mitchell Thomas Duke": "Mitchell Duke",
    "Riley Patrick McGree": "Riley McGree",
    "Aïssa Bilal Laïdouni": "Aïssa Laïdouni",
    "Ellyes Joris Skhiri": "Ellyes Skhiri",
    "Youssef Msakni": "Youssef Msakni",
    "Joel Nathaniel Campbell Samuels": "Joel Campbell",
    "Keysher Fuller Spence": "Keysher Fuller",
    "Yeltsin Ignacio Tejeda Valverde": "Yeltsin Tejeda",
    "Celso Borges Mora": "Celso Borges",
    "Federico Santiago Valverde Dipetta": "Federico Valverde",
    "Rodrigo Bentancur Colmán": "Rodrigo Bentancur",
    "Darwin Gabriel Núñez Ribeiro": "Darwin Núñez",
    "Luis Alberto Suárez Díaz": "Luis Suárez",
    "Giorgian Daniel De Arrascaeta Benedetti": "De Arrascaeta",
    "José María Giménez de Vargas": "José Giménez",
    "Mathías Olivera Miramontes": "Mathías Olivera",
    "Xherdan Shaqiri": "Xherdan Shaqiri",
    "Ritsu Doan": "Ritsu Doan",
    "Toni Kroos": "Toni Kroos",
    "Joachim Andersen": "Joachim Andersen",
    "Pierre-Emile Højbjerg": "Pierre-Emile Højbjerg",
    "Joakim Mæhle": "Joakim Mæhle",
    "Andreas Bødtker Christensen": "Andreas Christensen",
    "Morten Blom Due Hjulmand": "Morten Hjulmand",
    "Rasmus Winther Højlund": "Rasmus Højlund",
    "Jonas Older Wind": "Jonas Wind",
    "Mikkel Krogh Damsgaard": "Mikkel Damsgaard",
    "Marc Guehi": "Marc Guéhi",
    "Kieran John Trippier": "Kieran Trippier",
    "Trent John Alexander-Arnold": "Trent Alexander-Arnold",
    "Kobbie Boateng Mainoo": "Kobbie Mainoo",
    "Cole Jermaine Palmer": "Cole Palmer",
    "Ollie George Arthur Watkins": "Ollie Watkins",
    "Marcus Rashford": "Marcus Rashford",
    "Jack Peter Grealish": "Jack Grealish",
    "Luke Paul Hoare Shaw": "Luke Shaw",
    "Harry Jacob Maguire": "Harry Maguire",
    "Jordan Brian Henderson": "Jordan Henderson",
    "Mason Tony Mount": "Mason Mount",
    "Raheem Shaquille Sterling": "Raheem Sterling",
    "Adrien Rabiot": "Adrien Rabiot",
    "N'Golo Kanté": "N'Golo Kanté",
    "Olivier Jonathan Giroud": "Olivier Giroud",
    "Raphaël Varane": "Raphaël Varane",
    "Ibrahima Konaté": "Ibrahima Konaté",
    "Benjamin Pavard": "Benjamin Pavard",
    "Bradley Barcola": "Bradley Barcola",
    "Kingsley Junior Coman": "Kingsley Coman",
    "Randal Kolo Muani": "Randal Kolo Muani",
    "David Raum": "David Raum",
    "Maximilian Mittelstädt": "Maximilian Mittelstädt",
    "Nico Schlotterbeck": "Nico Schlotterbeck",
    "Leroy Aziz Sané": "Leroy Sané",
    "Serge David Gnabry": "Serge Gnabry",
    "Leon Christoph Goretzka": "Leon Goretzka",
    "Thomas Müller": "Thomas Müller",
    "Niklas Süle": "Niklas Süle",
    "Thilo Kehrer": "Thilo Kehrer",
    "Emre Can": "Emre Can",
    "Pascal Groß": "Pascal Groß",
    "Chris Führich": "Chris Führich",
    "Maximilian Beier": "Maximilian Beier",
    "Deniz Undav": "Deniz Undav",
    "Romelu Menama Lukaku Bolingoli": "Romelu Lukaku",
    "Romelu Lukaku Bolingoli": "Romelu Lukaku",
    "Romelu Menama Lukaku": "Romelu Lukaku",
    "Bruno Guimarães Rodriguez Moura": "Bruno Guimarães",
    "Éverton Ribeiro": "Éverton Ribeiro",
    "Rodrygo Silva de Goes": "Rodrygo",
    "Gabriel Teodoro Martinelli Silva": "Gabriel Martinelli",
    "Antony Matheus dos Santos": "Antony",
    "Pedro Guilherme Abreu dos Santos": "Pedro",
    "Bremer": "Gleison Bremer",
    "Leandro Trossard": "Leandro Trossard",
    "Amadou Ba Zeund Georges Mvom Onana": "Amadou Onana",
    "Youri Marion A. Tielemans": "Youri Tielemans",
    "Timothy Castagne": "Timothy Castagne",
    "Arthur Nicolas Theate": "Arthur Theate",
    "Wout Faes": "Wout Faes",
    "Jan Bert Lieve Vertonghen": "Jan Vertonghen",
    "Toby Albertine Maurits Alderweireld": "Toby Alderweireld",
    "Axel Laurent Angel Lambert Witsel": "Axel Witsel",
    "Eden Michael Hazard": "Eden Hazard",
    "Yannick Ferreira Carrasco": "Yannick Carrasco",
    "Thomas Meunier": "Thomas Meunier",
    "Loïs Openda": "Loïs Openda",
    "Johan Bakayoko": "Johan Bakayoko",
    "Dodi Lukébakio Ngandoli": "Dodi Lukébakio",
}


def clean_name(raw: str) -> str:
    if raw in NAME_MAP:
        return NAME_MAP[raw]
    parts = raw.split()
    if len(parts) <= 2:
        return raw
    return f"{parts[0]} {parts[-1]}"


def map_role_bucket(pos: str) -> str:
    p = str(pos)
    if "Goalkeeper" in p:
        return "GK"
    if "Center Back" in p:
        return "CB"
    if "Back" in p:
        return "FB"
    if "Defensive Midfield" in p or "Center Midfield" in p or p in ("Left Midfield", "Right Midfield"):
        return "CM"
    if "Attacking Midfield" in p or "Wing" in p:
        return "AM/W"
    if "Forward" in p or "Striker" in p:
        return "CF"
    return "CM"


def parse_all_149_matches():
    ev_files = sorted(EV_CACHE.glob("ev_*.json"))
    assert len(ev_files) == 149, f"Expected 149 matches, found {len(ev_files)}"

    minute_rows = []
    stint_player_rows = []
    team_match_rows = []
    sub_events_all = []
    score_state_minutes = []  # (match_id, team, score_diff_bucket, xg, pressures, final_third, long_passes, passes, actions)

    # Accumulate minute-by-minute match stats (min 0..89 -> display 1..90)
    min_agg = {m: {"matches": 0, "actions": 0, "pressures": 0, "carries": 0, "passes": 0,
                   "pass_comp": 0, "shots": 0, "xg": 0.0, "prog_passes": 0} for m in range(90)}
    # Position x 15-min bin for Starters vs Fresh Subs
    pos_bin_agg = {}  # (role, bin_idx, is_sub_fresh) -> dict

    for fp in ev_files:
        mid = int(fp.stem.replace("ev_", ""))
        events = json.loads(fp.read_text(encoding="utf-8"))

        # Identify the two teams from Starting XI events
        xis = [e for e in events if e.get("type", {}).get("name") == "Starting XI"]
        if len(xis) < 2:
            continue
        teams = [x["team"]["name"] for x in xis[:2]]
        t0, t1 = teams[0], teams[1]

        # Track starting lineups & player stints
        # player_info[(team, pid)] = {name, role, is_starter, enter_min, exit_min, is_gk}
        p_info = {}
        for xi in xis[:2]:
            tm = xi["team"]["name"]
            for p in xi.get("tactics", {}).get("lineup", []):
                pid = p["player"]["id"]
                pname = p["player"]["name"]
                pos = p["position"]["name"]
                role = map_role_bucket(pos)
                p_info[(tm, pid)] = {
                    "match_id": mid, "team": tm, "player_id": pid, "player_name": pname,
                    "role": role, "is_gk": int(role == "GK"), "is_starter": 1,
                    "enter_min": 0.0, "exit_min": 90.0,
                    "actions_60_90": 0, "press_60_90": 0, "carries_60_90": 0,
                    "passes_60_90": 0, "pass_comp_60_90": 0, "prog_60_90": 0,
                    "shots_60_90": 0, "xg_60_90": 0.0,
                    "actions_first15": 0, "press_first15": 0, "carries_first15": 0,
                    "passes_first15": 0, "pass_comp_first15": 0, "prog_first15": 0,
                    "shots_first15": 0, "xg_first15": 0.0,
                    "total_sub_actions": 0, "total_sub_press": 0, "total_sub_prog": 0,
                    "total_sub_shots": 0, "total_sub_xg": 0.0, "total_sub_goals": 0,
                }

        # Determine regular-time max minute (cap regulation analysis at 90 for clean comparability; track actual match end for stints)
        reg_events = [e for e in events if e.get("period", 1) in (1, 2)]
        max_reg_min = max((e.get("minute", 0) for e in reg_events), default=90)
        max_reg_min = max(90.0, min(float(max_reg_min), 105.0))
        for k in p_info:
            p_info[k]["exit_min"] = max_reg_min

        # First pass for substitutions & red cards in regulation time
        team_subs = {t0: [], t1: []}
        team_yellows_pre = {t0: 0, t1: 0}
        team_red_pre = {t0: 0, t1: 0}

        for e in reg_events:
            et = e.get("type", {}).get("name", "")
            tm = e.get("team", {}).get("name", "")
            mn = float(e.get("minute", 0)) + float(e.get("second", 0)) / 60.0
            if et == "Substitution" and tm in team_subs:
                sub_obj = e.get("substitution", {})
                out_p = e.get("player", {})
                in_p = sub_obj.get("replacement", {})
                outcome = sub_obj.get("outcome", {}).get("name", "Tactical")
                pos = e.get("position", {}).get("name", "Center Midfield")
                role = map_role_bucket(pos)
                if (tm, out_p.get("id")) in p_info:
                    p_info[(tm, out_p["id"])]["exit_min"] = mn
                    role = p_info[(tm, out_p["id"])]["role"]
                if in_p.get("id") is not None:
                    p_info[(tm, in_p["id"])] = {
                        "match_id": mid, "team": tm, "player_id": in_p["id"],
                        "player_name": in_p["name"], "role": role, "is_gk": int(role == "GK"),
                        "is_starter": 0, "enter_min": mn, "exit_min": max_reg_min,
                        "actions_60_90": 0, "press_60_90": 0, "carries_60_90": 0,
                        "passes_60_90": 0, "pass_comp_60_90": 0, "prog_60_90": 0,
                        "shots_60_90": 0, "xg_60_90": 0.0,
                        "actions_first15": 0, "press_first15": 0, "carries_first15": 0,
                        "passes_first15": 0, "pass_comp_first15": 0, "prog_first15": 0,
                        "shots_first15": 0, "xg_first15": 0.0,
                        "total_sub_actions": 0, "total_sub_press": 0, "total_sub_prog": 0,
                        "total_sub_shots": 0, "total_sub_xg": 0.0, "total_sub_goals": 0,
                    }
                team_subs[tm].append({"minute": mn, "outcome": outcome, "in_id": in_p.get("id"), "in_name": in_p.get("name"), "role": role})
                sub_events_all.append({
                    "match_id": mid, "team": tm, "minute": mn, "outcome": outcome,
                    "player_out": out_p.get("name"), "player_in": in_p.get("name"), "role": role
                })
            # Cards
            card = None
            if et == "Foul Committed":
                card = e.get("foul_committed", {}).get("card", {}).get("name")
            elif et == "Bad Behaviour":
                card = e.get("bad_behaviour", {}).get("card", {}).get("name")
            if card and tm in team_yellows_pre:
                if "Red" in card or "Second Yellow" in card:
                    pid = e.get("player", {}).get("id")
                    if (tm, pid) in p_info:
                        p_info[(tm, pid)]["exit_min"] = mn
                    if mn <= 55.0:
                        team_red_pre[tm] += 1
                elif "Yellow" in card and mn <= 55.0:
                    team_yellows_pre[tm] += 1

        # Track live score & pre/post window stats for Causal PSM-DiD
        # Windows:
        #   Placebo early: 0..25 vs 25..45
        #   Pre-treatment: 0..55 (strictly before 55'-68' decision window)
        #   Post-treatment: 68..90+ (strictly after decision window)
        goals = {t0: 0, t1: 0}
        score_at_55 = {t0: 0, t1: 0}
        win = {
            t: {
                "p1_xg": 0.0, "p2_xg": 0.0,
                "pre_xg": 0.0, "post_xg": 0.0,
                "pre_shots": 0, "post_shots": 0,
                "pre_press": 0, "post_press": 0,
                "pre_f3": 0, "post_f3": 0,
                "pre_passes": 0, "post_passes": 0,
                "pre_f3_passes": 0, "post_f3_passes": 0,
            } for t in [t0, t1]
        }

        # Track exact minute-by-minute score-state transitions for Game-State Elasticity
        # Record goal timestamps
        goal_times = []
        for e in reg_events:
            et = e.get("type", {}).get("name", "")
            tm = e.get("team", {}).get("name", "")
            mn = float(e.get("minute", 0)) + float(e.get("second", 0)) / 60.0
            if et == "Shot" and e.get("shot", {}).get("outcome", {}).get("name") == "Goal" and tm in goals:
                goal_times.append((mn, tm))
            elif et == "Own Goal For" and tm in goals:
                goal_times.append((mn, tm))
        goal_times.sort(key=lambda x: x[0])

        # Compute exact minutes spent in each score_diff bucket for each team
        def score_at(t_min, team):
            s_for = sum(1 for gt, gtm in goal_times if gt < t_min and gtm == team)
            s_ag = sum(1 for gt, gtm in goal_times if gt < t_min and gtm != team)
            return s_for - s_ag

        # Integrate score-state duration over [0, max_reg_min]
        cuts = [0.0] + [gt for gt, _ in goal_times if 0.0 < gt < max_reg_min] + [max_reg_min]
        ss_dur = {(t, b): 0.0 for t in [t0, t1] for b in [-2, -1, 0, 1, 2]}
        ss_ev = {(t, b): {"xg": 0.0, "shots": 0, "press": 0, "f3_passes": 0, "opp_f3_passes": 0, "passes": 0, "long_passes": 0, "actions": 0}
                 for t in [t0, t1] for b in [-2, -1, 0, 1, 2]}

        for i in range(len(cuts) - 1):
            a, b_t = cuts[i], cuts[i + 1]
            dt = b_t - a
            if dt <= 0:
                continue
            mid_t = 0.5 * (a + b_t)
            for tm in [t0, t1]:
                sd = max(-2, min(2, score_at(mid_t, tm)))
                ss_dur[(tm, sd)] += dt

        for m in range(90):
            min_agg[m]["matches"] += 1

        # Main event scan
        for e in reg_events:
            et = e.get("type", {}).get("name", "")
            tm = e.get("team", {}).get("name", "")
            if tm not in win:
                continue
            opp = t1 if tm == t0 else t0
            mn_int = int(e.get("minute", 0))
            mn = float(mn_int) + float(e.get("second", 0)) / 60.0
            loc = e.get("location")
            x = float(loc[0]) if loc and len(loc) >= 2 else np.nan
            pid = e.get("player", {}).get("id")

            # Score state at event
            sd = max(-2, min(2, score_at(mn, tm)))
            opp_sd = -sd

            is_action = et in ("Pass", "Carry", "Shot", "Dribble", "Ball Recovery", "Interception", "Duel", "Clearance", "Block", "Pressure")
            is_press = et == "Pressure"
            is_carry = et == "Carry"
            is_pass = et == "Pass"
            is_shot = et == "Shot"

            xg = float(e.get("shot", {}).get("statsbomb_xg", 0.0)) if is_shot else 0.0
            is_goal = is_shot and e.get("shot", {}).get("outcome", {}).get("name") == "Goal"
            pass_comp = 0
            is_prog = 0
            is_long = 0
            if is_pass:
                pobj = e.get("pass", {})
                pass_comp = 1 if "outcome" not in pobj else 0
                plen = float(pobj.get("length", 0.0))
                is_long = 1 if plen >= 30.0 else 0
                eloc = pobj.get("end_location")
                if eloc and len(eloc) >= 2 and not math.isnan(x):
                    ex = float(eloc[0])
                    if pass_comp and (ex - x) >= 10.0 and ex >= 60.0:
                        is_prog = 1

            is_f3 = 1 if (not math.isnan(x) and x >= 80.0) else 0

            # Score-state stats
            if is_action:
                ss_ev[(tm, sd)]["actions"] += 1
            if is_press:
                ss_ev[(tm, sd)]["press"] += 1
            if is_shot:
                ss_ev[(tm, sd)]["shots"] += 1
                ss_ev[(tm, sd)]["xg"] += xg
            if is_pass:
                ss_ev[(tm, sd)]["passes"] += 1
                ss_ev[(tm, sd)]["long_passes"] += is_long
                if is_f3:
                    ss_ev[(tm, sd)]["f3_passes"] += 1
                    ss_ev[(opp, opp_sd)]["opp_f3_passes"] += 1

            # Minute-by-minute (0..89 for clean 1'..90' spline without 45+ / 90+ stoppage spikes)
            if 0 <= mn_int < 90:
                if (e.get("period") == 1 and mn_int < 45) or (e.get("period") == 2 and 45 <= mn_int < 90):
                    ma = min_agg[mn_int]
                    if is_action:
                        ma["actions"] += 1
                    if is_press:
                        ma["pressures"] += 1
                    if is_carry:
                        ma["carries"] += 1
                    if is_pass:
                        ma["passes"] += 1
                        ma["pass_comp"] += pass_comp
                        ma["prog_passes"] += is_prog
                    if is_shot:
                        ma["shots"] += 1
                        ma["xg"] += xg

            # Pre/post windows for Causal Sub DiD
            if mn < 25.0:
                win[tm]["p1_xg"] += xg
            elif mn < 45.0:
                win[tm]["p2_xg"] += xg

            if mn < 55.0:
                win[tm]["pre_xg"] += xg
                win[tm]["pre_shots"] += int(is_shot)
                win[tm]["pre_press"] += int(is_press)
                win[tm]["pre_f3"] += int(is_f3 and is_action)
                if is_pass:
                    win[tm]["pre_passes"] += 1
                    win[tm]["pre_f3_passes"] += is_f3
            elif mn >= 68.0:
                win[tm]["post_xg"] += xg
                win[tm]["post_shots"] += int(is_shot)
                win[tm]["post_press"] += int(is_press)
                win[tm]["post_f3"] += int(is_f3 and is_action)
                if is_pass:
                    win[tm]["post_passes"] += 1
                    win[tm]["post_f3_passes"] += is_f3

            # Player stint stats
            if (tm, pid) in p_info and p_info[(tm, pid)]["is_gk"] == 0:
                pi = p_info[(tm, pid)]
                # 15-min positional bins (0..5 for 0-15 .. 75-90)
                if 0 <= mn_int < 90 and ((e.get("period") == 1 and mn_int < 45) or (e.get("period") == 2 and 45 <= mn_int < 90)):
                    b_idx = min(5, mn_int // 15)
                    key = (pi["role"], b_idx, 0 if pi["is_starter"] == 1 else 1)
                    if key not in pos_bin_agg:
                        pos_bin_agg[key] = {"actions": 0, "press": 0, "carries": 0, "passes": 0, "pass_comp": 0, "prog": 0, "xg": 0.0, "player_mins": 0.0}
                    if is_action:
                        pos_bin_agg[key]["actions"] += 1
                    if is_press:
                        pos_bin_agg[key]["press"] += 1
                    if is_carry:
                        pos_bin_agg[key]["carries"] += 1
                    if is_pass:
                        pos_bin_agg[key]["passes"] += 1
                        pos_bin_agg[key]["pass_comp"] += pass_comp
                        pos_bin_agg[key]["prog"] += is_prog
                    if is_shot:
                        pos_bin_agg[key]["xg"] += xg

                # Compare 60'-90' window for Starters vs Fresh Subs (first 15 min after entry)
                if 60.0 <= mn <= max_reg_min:
                    if is_action:
                        pi["actions_60_90"] += 1
                    if is_press:
                        pi["press_60_90"] += 1
                    if is_carry:
                        pi["carries_60_90"] += 1
                    if is_pass:
                        pi["passes_60_90"] += 1
                        pi["pass_comp_60_90"] += pass_comp
                        pi["prog_60_90"] += is_prog
                    if is_shot:
                        pi["shots_60_90"] += 1
                        pi["xg_60_90"] += xg

                if pi["is_starter"] == 0:
                    if is_action:
                        pi["total_sub_actions"] += 1
                    if is_press:
                        pi["total_sub_press"] += 1
                    if is_prog:
                        pi["total_sub_prog"] += 1
                    if is_shot:
                        pi["total_sub_shots"] += 1
                        pi["total_sub_xg"] += xg
                    if is_goal:
                        pi["total_sub_goals"] += 1
                    if 0.0 <= (mn - pi["enter_min"]) <= 15.0:
                        if is_action:
                            pi["actions_first15"] += 1
                        if is_press:
                            pi["press_first15"] += 1
                        if is_carry:
                            pi["carries_first15"] += 1
                        if is_pass:
                            pi["passes_first15"] += 1
                            pi["pass_comp_first15"] += pass_comp
                            pi["prog_first15"] += is_prog
                        if is_shot:
                            pi["shots_first15"] += 1
                            pi["xg_first15"] += xg

        # Add exact player-minutes to positional bins
        for pi in p_info.values():
            if pi["is_gk"] == 1:
                continue
            for b_idx in range(6):
                b_start, b_end = b_idx * 15.0, (b_idx + 1) * 15.0
                ov = max(0.0, min(pi["exit_min"], b_end) - max(pi["enter_min"], b_start))
                if ov > 0:
                    key = (pi["role"], b_idx, 0 if pi["is_starter"] == 1 else 1)
                    if key not in pos_bin_agg:
                        pos_bin_agg[key] = {"actions": 0, "press": 0, "carries": 0, "passes": 0, "pass_comp": 0, "prog": 0, "xg": 0.0, "player_mins": 0.0}
                    pos_bin_agg[key]["player_mins"] += ov
            # Compute exposure in 60..max_reg_min and first15
            pi["mins_60_90"] = max(0.0, min(pi["exit_min"], max_reg_min) - max(pi["enter_min"], 60.0))
            pi["mins_first15"] = max(0.0, min(pi["exit_min"], pi["enter_min"] + 15.0) - pi["enter_min"]) if pi["is_starter"] == 0 else 0.0
            pi["total_sub_mins"] = max(0.0, pi["exit_min"] - pi["enter_min"]) if pi["is_starter"] == 0 else 0.0
            stint_player_rows.append(pi)

        # Score-state rows
        for tm in [t0, t1]:
            for b in [-2, -1, 0, 1, 2]:
                if ss_dur[(tm, b)] > 0:
                    row = {"match_id": mid, "team": tm, "score_bucket": b, "minutes": ss_dur[(tm, b)]}
                    row.update(ss_ev[(tm, b)])
                    score_state_minutes.append(row)

        # Team-match causal rows
        post_dur = max(15.0, max_reg_min - 68.0)
        for tm in [t0, t1]:
            opp = t1 if tm == t0 else t0
            subs_tm = team_subs[tm]
            # Proactive tactical sub in 46..68 (excluding first-half forced subs)
            early_tactical = [s for s in subs_tm if 45.0 <= s["minute"] <= 68.0 and s["outcome"] != "Injury"]
            any_early = [s for s in subs_tm if 45.0 <= s["minute"] <= 68.0]
            first_sub_min = min((s["minute"] for s in subs_tm if s["minute"] >= 45.0), default=95.0)
            # Pre-treatment covariates (0..55)
            sd_55 = score_at(55.0, tm)
            pre_f3_tot = win[tm]["pre_f3_passes"] + win[opp]["pre_f3_passes"]
            post_f3_tot = win[tm]["post_f3_passes"] + win[opp]["post_f3_passes"]
            pre_ft = 100.0 * win[tm]["pre_f3_passes"] / pre_f3_tot if pre_f3_tot > 0 else 50.0
            post_ft = 100.0 * win[tm]["post_f3_passes"] / post_f3_tot if post_f3_tot > 0 else 50.0

            pre_xg_diff_p30 = (win[tm]["pre_xg"] - win[opp]["pre_xg"]) * (30.0 / 55.0)
            post_xg_diff_p30 = (win[tm]["post_xg"] - win[opp]["post_xg"]) * (30.0 / post_dur)
            pre_press_p30 = win[tm]["pre_press"] * (30.0 / 55.0)
            post_press_p30 = win[tm]["post_press"] * (30.0 / post_dur)
            pre_f3_p30 = win[tm]["pre_f3"] * (30.0 / 55.0)
            post_f3_p30 = win[tm]["post_f3"] * (30.0 / post_dur)

            p1_xg_diff = (win[tm]["p1_xg"] - win[opp]["p1_xg"]) * (30.0 / 25.0)
            p2_xg_diff = (win[tm]["p2_xg"] - win[opp]["p2_xg"]) * (30.0 / 20.0)

            team_match_rows.append({
                "match_id": mid, "team": tm, "opponent": opp,
                "treated_early_sub": int(len(early_tactical) >= 1),
                "n_early_subs": len(early_tactical),
                "n_total_subs": len(subs_tm),
                "first_sub_min": first_sub_min,
                "score_diff_55": sd_55,
                "pre_xg_for": win[tm]["pre_xg"],
                "pre_xg_ag": win[opp]["pre_xg"],
                "pre_xg_diff_p30": pre_xg_diff_p30,
                "post_xg_diff_p30": post_xg_diff_p30,
                "did_xg_diff_p30": post_xg_diff_p30 - pre_xg_diff_p30,
                "placebo_did_xg_p30": p2_xg_diff - p1_xg_diff,
                "pre_field_tilt": pre_ft,
                "post_field_tilt": post_ft,
                "did_field_tilt": post_ft - pre_ft,
                "pre_press_p30": pre_press_p30,
                "post_press_p30": post_press_p30,
                "did_press_p30": post_press_p30 - pre_press_p30,
                "pre_f3_p30": pre_f3_p30,
                "post_f3_p30": post_f3_p30,
                "did_f3_p30": post_f3_p30 - pre_f3_p30,
                "pre_shots_diff": win[tm]["pre_shots"] - win[opp]["pre_shots"],
                "pre_yellows": team_yellows_pre[tm],
                "pre_red": team_red_pre[tm],
                "opp_early_sub": int(len([s for s in team_subs[opp] if 45.0 <= s["minute"] <= 68.0 and s["outcome"] != "Injury"]) >= 1),
            })

    # Convert minute_agg to DataFrame
    for m in range(90):
        d = min_agg[m]
        n = max(1, d["matches"])
        minute_rows.append({
            "minute": m + 1,
            "half": 1 if m < 45 else 2,
            "actions_per_match_min": d["actions"] / n,
            "pressures_per_match_min": d["pressures"] / n,
            "carries_per_match_min": d["carries"] / n,
            "passes_per_match_min": d["passes"] / n,
            "pass_comp_pct": 100.0 * d["pass_comp"] / max(1, d["passes"]),
            "prog_passes_per_match_min": d["prog_passes"] / n,
            "xg_per_match_min": d["xg"] / n,
        })

    df_min = pd.DataFrame(minute_rows)
    df_stints = pd.DataFrame(stint_player_rows)
    df_tm = pd.DataFrame(team_match_rows)
    df_ss = pd.DataFrame(score_state_minutes)
    df_subs = pd.DataFrame(sub_events_all)

    pos_rows = []
    for (role, b_idx, is_sub), v in pos_bin_agg.items():
        pm = max(1.0, v["player_mins"])
        pos_rows.append({
            "role": role, "bin_idx": b_idx,
            "interval": ["0-15'", "15-30'", "30-45'", "45-60'", "60-75'", "75-90'"][b_idx],
            "is_sub": is_sub, "player_mins": pm,
            "actions_p90": 90.0 * v["actions"] / pm,
            "press_p90": 90.0 * v["press"] / pm,
            "carries_p90": 90.0 * v["carries"] / pm,
            "pass_comp_pct": 100.0 * v["pass_comp"] / max(1, v["passes"]),
            "prog_p90": 90.0 * v["prog"] / pm,
            "xg_p90": 90.0 * v["xg"] / pm,
        })
    df_pos = pd.DataFrame(pos_rows)
    return df_min, df_stints, df_tm, df_ss, df_subs, df_pos


def run_causal_psm_did(df_tm: pd.DataFrame):
    covs = ["score_diff_55", "pre_xg_diff_p30", "pre_field_tilt", "pre_press_p30", "pre_shots_diff", "pre_yellows", "opp_early_sub"]
    df = df_tm.copy().reset_index(drop=True)
    X = StandardScaler().fit_transform(df[covs].values)
    T = df["treated_early_sub"].values

    clf = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
    clf.fit(X, T)
    ps = np.clip(clf.predict_proba(X)[:, 1], 0.05, 0.95)
    df["propensity"] = ps

    # 1:1 Nearest-Neighbor Propensity Matching (with replacement within caliper 0.15)
    t_idx = df.index[df["treated_early_sub"] == 1].values
    c_idx = df.index[df["treated_early_sub"] == 0].values
    matched_pairs = []
    for ti in t_idx:
        diffs = np.abs(df.loc[c_idx, "propensity"].values - df.loc[ti, "propensity"])
        best_pos = int(np.argmin(diffs))
        if diffs[best_pos] <= 0.15:
            matched_pairs.append((ti, c_idx[best_pos]))

    t_matched = df.loc[[p[0] for p in matched_pairs]]
    c_matched = df.loc[[p[1] for p in matched_pairs]]

    # Standardized Mean Difference (SMD) Before vs After
    smd_rows = []
    for c in covs:
        t_b = df.loc[t_idx, c]
        c_b = df.loc[c_idx, c]
        sd_b = math.sqrt(0.5 * (t_b.var() + c_b.var())) + 1e-9
        smd_before = (t_b.mean() - c_b.mean()) / sd_b

        t_a = t_matched[c]
        c_a = c_matched[c]
        smd_after = (t_a.mean() - c_a.mean()) / sd_b
        smd_rows.append({"covariate": c, "smd_before": round(float(smd_before), 4), "smd_after": round(float(smd_after), 4)})

    # Estimate Naive, PSM-DiD, and Doubly-Robust / IPW-ATT with 1,000 bootstrap CIs
    rng = np.random.default_rng(42)
    outcomes = [
        ("did_press_p30", "Pressing Surge (Δ Pressures / 30m)"),
        ("did_f3_p30", "Final-Third Tempo (Δ F3 Actions / 30m)"),
        ("did_field_tilt", "Territory Shift (Δ Field Tilt %)"),
        ("did_xg_diff_p30", "Net Threat (Δ xG Diff / 30m)"),
        ("placebo_did_xg_p30", "Placebo Pre-Trend (25-45' vs 0-25' xG)"),
    ]
    att_results = []
    for col, label in outcomes:
        naive = float(df.loc[t_idx, col].mean() - df.loc[c_idx, col].mean())
        pair_diffs = t_matched[col].values - c_matched[col].values
        psm_att = float(np.mean(pair_diffs))
        # Bootstrap 95% CI on matched pairs
        boot = np.array([np.mean(rng.choice(pair_diffs, size=len(pair_diffs), replace=True)) for _ in range(1000)])
        ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        p_val = float(2.0 * min(np.mean(boot <= 0), np.mean(boot >= 0)))

        # IPW-ATT: weight controls by ps/(1-ps)
        w_c = df.loc[c_idx, "propensity"].values / (1.0 - df.loc[c_idx, "propensity"].values)
        ipw_att = float(df.loc[t_idx, col].mean() - np.average(df.loc[c_idx, col].values, weights=w_c))

        att_results.append({
            "outcome": col, "label": label,
            "naive_diff": round(naive, 4),
            "psm_did_att": round(psm_att, 4),
            "ci95_low": round(ci_lo, 4),
            "ci95_high": round(ci_hi, 4),
            "ipw_att": round(ipw_att, 4),
            "boot_p": round(p_val, 4),
        })

    return df, pd.DataFrame(smd_rows), pd.DataFrame(att_results), len(matched_pairs)


def run_milp_squad_optimizer(vaep_df: pd.DataFrame, df_stints: pd.DataFrame):
    # Enrich 358 real players with pressing workrate from raw stints
    press_agg = df_stints.groupby("player_id").agg(
        total_press=("press_60_90", "sum"),
    ).reset_index()

    df = vaep_df.copy()
    df["clean_name"] = df["player_name"].apply(clean_name)
    df["role_bucket"] = df["position"].apply(map_role_bucket)
    df = df[df["role_bucket"] != "GK"].copy().reset_index(drop=True)

    # Compute transparent composite metrics strictly from real StatsBomb outputs:
    # Attacking Value = vaep_off_p90 + 0.5 * total_xt_p90
    # Defensive Stability = vaep_def_p90 + 0.01 * pass_comp_pct (ball retention security)
    # Overall Objective = vaep_p90 + 0.50 * total_xt_p90
    df["off_score"] = df["vaep_off_p90"] + 0.50 * df["total_xt_p90"]
    df["def_score"] = df["vaep_def_p90"] + 0.005 * (df["pass_comp_pct"] - 75.0)
    df["total_score"] = df["vaep_p90"] + 0.50 * df["total_xt_p90"]
    # Reliability weight (minutes played)
    n = len(df)
    teams = sorted(df["team"].unique())

    formations = {
        "4-3-3": {"CB": 2, "FB": 2, "CM": 3, "AM/W": 2, "CF": 1},
        "3-4-2-1": {"CB": 3, "FB": 2, "CM": 2, "AM/W": 2, "CF": 1},
        "4-2-3-1": {"CB": 2, "FB": 2, "CM": 2, "AM/W": 3, "CF": 1},
    }

    def solve_xi(form_name: str, w_def: float = 0.0, max_per_team: int = 2, min_avg_mins: float = 400.0):
        slots = formations[form_name]
        # Maximize sum((total_score + w_def * def_score) * x_i) -> minimize negative
        c = -(df["total_score"].values + w_def * df["def_score"].values)
        rows = []
        lb = []
        ub = []

        # 1. Exact formation slot constraints
        for role, req in slots.items():
            row = (df["role_bucket"].values == role).astype(float)
            rows.append(row)
            lb.append(float(req))
            ub.append(float(req))

        # 2. Total outfield players == 10
        rows.append(np.ones(n))
        lb.append(10.0)
        ub.append(10.0)

        # 3. Max players per club/nation <= max_per_team (anti-concentration constraint)
        for tm in teams:
            row = (df["team"].values == tm).astype(float)
            if row.sum() > max_per_team:
                rows.append(row)
                lb.append(0.0)
                ub.append(float(max_per_team))

        # 4. Minimum squad sample reliability (avg minutes >= min_avg_mins -> sum(minutes) >= 10 * min_avg_mins)
        rows.append(df["minutes"].values.astype(float))
        lb.append(10.0 * min_avg_mins)
        ub.append(1e9)

        # 5. Minimum collective pass completion floor >= 78%
        rows.append(df["pass_comp_pct"].values.astype(float))
        lb.append(10.0 * 78.0)
        ub.append(1e9)

        A = np.vstack(rows)
        constraints = LinearConstraint(A, lb, ub)
        integrality = np.ones(n)
        bounds = Bounds(0, 1)
        res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
        assert res.success, f"MILP failed for {form_name}: {res.message}"
        chosen = df.iloc[np.where(res.x > 0.5)[0]].copy()
        chosen["formation"] = form_name
        return chosen

    optimal_xis = {}
    for fname in formations:
        xi = solve_xi(fname, w_def=0.25, max_per_team=2, min_avg_mins=420.0)
        optimal_xis[fname] = xi

    # Trace Exact 18-Point Pareto Frontier (Offense vs Defense weight sweep) across all 3 formations
    pareto_rows = []
    weights = np.linspace(-0.2, 4.5, 18)
    for fname in formations:
        for w in weights:
            xi = solve_xi(fname, w_def=float(w), max_per_team=2, min_avg_mins=420.0)
            pareto_rows.append({
                "formation": fname,
                "def_weight": round(float(w), 3),
                "sum_vaep_p90": round(float(xi["vaep_p90"].sum()), 4),
                "sum_off_score": round(float(xi["off_score"].sum()), 4),
                "sum_xt_p90": round(float(xi["total_xt_p90"].sum()), 4),
                "sum_def_score": round(float(xi["def_score"].sum()), 4),
                "sum_vaep_def_p90": round(float(xi["vaep_def_p90"].sum()), 4),
                "avg_pass_comp": round(float(xi["pass_comp_pct"].mean()), 2),
                "avg_minutes": round(float(xi["minutes"].mean()), 1),
            })

    df_pareto = pd.DataFrame(pareto_rows)
    return df, optimal_xis, df_pareto


def make_all_10_visuals(df_min, df_stints, df_tm, df_ss, df_subs, df_pos, smd_df, att_df, df_players, optimal_xis, df_pareto):
    # =========================================================================
    # FIG 1: Minute-by-Minute Spline Fatigue Decay Curves (1'-90')
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), dpi=200)
    fig.suptitle("Minute-by-Minute Match Fatigue Decay — Natural Cubic Splines Across 149 Official Matches",
                 fontsize=14, fontweight="bold", color=TEXT, y=0.98)

    specs = [
        ("actions_per_match_min", "On-Ball Actions / Match-Min", CYAN),
        ("pressures_per_match_min", "Pressing Actions / Match-Min", ROSE),
        ("pass_comp_pct", "Pass Completion Rate (%)", EMERALD),
    ]
    for ax, (col, title, color) in zip(axes, specs):
        for half, h_col in [(1, color), (2, GOLD if color == CYAN else color)]:
            sub = df_min[df_min["half"] == half].copy()
            x = sub["minute"].values
            y = sub[col].values
            ax.scatter(x, y, s=22, alpha=0.55, color=color, edgecolors="none")
            # Smooth natural cubic spline OLS per half
            mod = smf.ols(f"{col} ~ cr(minute, df=4)", data=sub).fit()
            pred = mod.get_prediction(sub).summary_frame(alpha=0.05)
            ax.plot(x, pred["mean"], color=color, lw=2.6, label=f"Half {half} Spline" if half == 1 else None)
            ax.fill_between(x, pred["mean_ci_lower"], pred["mean_ci_upper"], color=color, alpha=0.16)
        ax.axvline(45.5, color=GOLD, ls="--", lw=1.4, alpha=0.85)
        ax.text(46.5, ax.get_ylim()[0] + 0.08 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                "Half-Time\nRecovery", color=GOLD, fontsize=8.5, fontweight="bold")
        ax.set_title(title, fontsize=11, color=color, pad=8)
        ax.set_xlabel("Match Minute (Regulation 1'–90')")
        ax.grid(True, ls=":")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "01_minute_by_minute_fatigue_curves.png", facecolor=BG)
    plt.close()

    # =========================================================================
    # FIG 2: Fresh Substitutes (0-15m Post-Entry) vs Fatigued Starters (60'-90')
    # =========================================================================
    starters_late = df_stints[(df_stints["is_starter"] == 1) & (df_stints["is_gk"] == 0) & (df_stints["mins_60_90"] >= 15.0)].copy()
    fresh_subs = df_stints[(df_stints["is_starter"] == 0) & (df_stints["is_gk"] == 0) & (df_stints["mins_first15"] >= 10.0) & (df_stints["enter_min"] >= 55.0)].copy()

    def rate_df(d, prefix, mcol):
        out = pd.DataFrame()
        out["Actions / 30m"] = 30.0 * d[f"actions_{prefix}"] / d[mcol]
        out["Pressures / 30m"] = 30.0 * d[f"press_{prefix}"] / d[mcol]
        out["Carries / 30m"] = 30.0 * d[f"carries_{prefix}"] / d[mcol]
        out["Prog Passes / 30m"] = 30.0 * d[f"prog_{prefix}"] / d[mcol]
        out["Shots / 30m"] = 30.0 * d[f"shots_{prefix}"] / d[mcol]
        out["xG / 30m"] = 30.0 * d[f"xg_{prefix}"] / d[mcol]
        return out

    r_start = rate_df(starters_late, "60_90", "mins_60_90")
    r_sub = rate_df(fresh_subs, "first15", "mins_first15")

    fresh_comp = []
    for col in r_start.columns:
        ms, mf = float(r_start[col].mean()), float(r_sub[col].mean())
        pct_lift = 100.0 * (mf - ms) / max(1e-9, ms)
        _, pval = stats.mannwhitneyu(r_sub[col], r_start[col], alternative="two-sided")
        fresh_comp.append({"metric": col, "starter_mean": ms, "sub_mean": mf, "lift_pct": pct_lift, "p_val": float(pval)})
    df_fresh = pd.DataFrame(fresh_comp)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=200)
    fig.suptitle(f"The Fresh-Legs Effect — Fresh Substitutes (n={len(fresh_subs)}) vs Fatigued Starters (n={len(starters_late)}) in 60'–90'",
                 fontsize=13.5, fontweight="bold", color=TEXT, y=0.98)

    y_pos = np.arange(len(df_fresh))
    colors = [EMERALD if v > 0 else ROSE for v in df_fresh["lift_pct"]]
    bars = ax1.barh(y_pos, df_fresh["lift_pct"], color=colors, height=0.58, alpha=0.92)
    ax1.axvline(0, color=MUTED, lw=1.2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_fresh["metric"], fontsize=10, fontweight="bold", color=TEXT)
    ax1.invert_yaxis()
    ax1.set_xlabel("Relative Surge of Fresh Subs vs Fatigued Starters (%)")
    ax1.set_title("Fresh-Sub Relative Intensity Lift (60'–90' Window)", color=EMERALD, fontsize=11.5)
    for b, row in zip(bars, df_fresh.itertuples()):
        sig = "***" if row.p_val < 0.001 else ("**" if row.p_val < 0.01 else ("*" if row.p_val < 0.05 else "ns"))
        xpos = b.get_width() + (1.2 if b.get_width() >= 0 else -1.2)
        ha = "left" if b.get_width() >= 0 else "right"
        ax1.text(xpos, b.get_y() + b.get_height() / 2, f"{row.lift_pct:+.1f}% ({sig})",
                 va="center", ha=ha, color=TEXT, fontsize=9.5, fontweight="bold")
    ax1.set_xlim(min(-58, df_fresh["lift_pct"].min() - 26), df_fresh["lift_pct"].max() + 24)
    ax1.grid(True, axis="x", ls=":")

    # Right panel: Pressing & xG distributions (bar comparison of absolute means with SE)
    sub_metrics = ["Pressures / 30m", "Carries / 30m", "Prog Passes / 30m", "Shots / 30m"]
    x_idx = np.arange(len(sub_metrics))
    w = 0.36
    s_vals = [r_start[m].mean() for m in sub_metrics]
    f_vals = [r_sub[m].mean() for m in sub_metrics]
    s_se = [r_start[m].sem() * 1.96 for m in sub_metrics]
    f_se = [r_sub[m].sem() * 1.96 for m in sub_metrics]
    ax2.bar(x_idx - w/2, s_vals, w, yerr=s_se, capsize=4, color=CYAN, alpha=0.82, label="Fatigued Starters (60'–90')", error_kw={"ecolor": TEXT})
    ax2.bar(x_idx + w/2, f_vals, w, yerr=f_se, capsize=4, color=EMERALD, alpha=0.92, label="Fresh Subs (First 15m)", error_kw={"ecolor": TEXT})
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([m.replace(" / 30m", "\n(/30m)") for m in sub_metrics], fontsize=9.5, color=TEXT)
    ax2.set_ylabel("Mean Rate per 30 Minutes (±95% CI)")
    ax2.set_title("Absolute Output Comparison (Mean ± 95% CI)", color=CYAN, fontsize=11.5)
    ax2.legend(frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=9)
    ax2.grid(True, axis="y", ls=":")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "02_fresh_subs_vs_fatigued_starters.png", facecolor=BG)
    plt.close()

    # =========================================================================
    # FIG 3: Positional Fatigue Decay Heatmap (Starters Across 6 Intervals)
    # =========================================================================
    st_pos = df_pos[df_pos["is_sub"] == 0].copy()
    roles_ord = ["CF", "AM/W", "CM", "FB", "CB"]
    int_ord = ["0-15'", "15-30'", "30-45'", "45-60'", "60-75'", "75-90'"]
    piv_press = st_pos.pivot(index="role", columns="interval", values="press_p90").reindex(index=roles_ord, columns=int_ord)
    piv_act = st_pos.pivot(index="role", columns="interval", values="actions_p90").reindex(index=roles_ord, columns=int_ord)
    # Normalize relative to 0-15' baseline (% change from opening 15 min)
    piv_press_rel = 100.0 * (piv_press.div(piv_press["0-15'"], axis=0) - 1.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4), dpi=200)
    fig.suptitle("Positional Fatigue Decay Profiles — Starters Across 15-Minute Match Intervals",
                 fontsize=13.5, fontweight="bold", color=TEXT, y=0.98)

    im1 = ax1.imshow(piv_press.values, cmap="magma", aspect="auto")
    ax1.set_xticks(range(len(int_ord))); ax1.set_xticklabels(int_ord, color=TEXT, fontsize=9.5)
    ax1.set_yticks(range(len(roles_ord))); ax1.set_yticklabels(roles_ord, color=TEXT, fontsize=10, fontweight="bold")
    ax1.set_title("Pressing Intensity (Pressures / 90 Min)", color=ROSE, fontsize=11.5)
    for i in range(len(roles_ord)):
        for j in range(len(int_ord)):
            val = piv_press.values[i, j]
            ax1.text(j, i, f"{val:.1f}", ha="center", va="center", color=TEXT if val < piv_press.values.max()*0.75 else "#000000",
                     fontsize=9.5, fontweight="bold")
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04).ax.tick_params(colors=MUTED)

    im2 = ax2.imshow(piv_press_rel.values, cmap="RdYlGn", vmin=-30, vmax=15, aspect="auto")
    ax2.set_xticks(range(len(int_ord))); ax2.set_xticklabels(int_ord, color=TEXT, fontsize=9.5)
    ax2.set_yticks(range(len(roles_ord))); ax2.set_yticklabels(roles_ord, color=TEXT, fontsize=10, fontweight="bold")
    ax2.set_title("Pressing Decay vs Opening 0–15' Baseline (%)", color=EMERALD, fontsize=11.5)
    for i in range(len(roles_ord)):
        for j in range(len(int_ord)):
            val = piv_press_rel.values[i, j]
            ax2.text(j, i, f"{val:+.1f}%", ha="center", va="center", color="#000000" if abs(val) < 16 else TEXT,
                     fontsize=9.5, fontweight="bold")
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04).ax.tick_params(colors=MUTED)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "03_positional_fatigue_decay_heatmap.png", facecolor=BG)
    plt.close()

    # =========================================================================
    # FIG 4: Causal Propensity Score Overlap & Covariate Balance Love Plot
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=200)
    fig.suptitle("Causal Identification Diagnostics — Propensity Overlap & Covariate Balance (Early Sub 46'–68')",
                 fontsize=13.5, fontweight="bold", color=TEXT, y=0.98)

    ps_t = df_tm.loc[df_tm["treated_early_sub"] == 1, "propensity"]
    ps_c = df_tm.loc[df_tm["treated_early_sub"] == 0, "propensity"]
    bins = np.linspace(0.05, 0.95, 16)
    ax1.hist(ps_t, bins=bins, alpha=0.65, color=EMERALD, density=True, label=f"Early Sub Treated (n={len(ps_t)})", edgecolor=BG)
    ax1.hist(ps_c, bins=bins, alpha=0.60, color=CYAN, density=True, label=f"Late/No Early Sub Control (n={len(ps_c)})", edgecolor=BG)
    ax1.set_xlabel("Estimated Propensity Score P(Early Tactical Sub | Pre-55' State)")
    ax1.set_ylabel("Density")
    ax1.set_title("Propensity Score Common Support Overlap", color=CYAN, fontsize=11.5)
    ax1.legend(frameon=True, facecolor=PANEL, edgecolor=GRID)
    ax1.grid(True, ls=":")

    nice_cov = {
        "score_diff_55": "Score Diff at 55'",
        "pre_xg_diff_p30": "Pre-55' xG Diff/30m",
        "pre_field_tilt": "Pre-55' Field Tilt %",
        "pre_press_p30": "Pre-55' Pressures/30m",
        "pre_shots_diff": "Pre-55' Shots Diff",
        "pre_yellows": "Pre-55' Yellow Cards",
        "opp_early_sub": "Opponent Early Sub",
    }
    y_cov = np.arange(len(smd_df))
    ax2.axvline(0.10, color=GOLD, ls="--", lw=1.5, label="Balance Threshold (|SMD| = 0.10)")
    ax2.scatter(np.abs(smd_df["smd_before"]), y_cov, s=85, color=ROSE, zorder=4, label="Unmatched Raw |SMD|")
    ax2.scatter(np.abs(smd_df["smd_after"]), y_cov, s=95, color=EMERALD, marker="D", zorder=5, label="PSM Matched |SMD|")
    for idx_r, row in smd_df.iterrows():
        ax2.plot([abs(row["smd_before"]), abs(row["smd_after"])], [idx_r, idx_r], color=MUTED, lw=1.2, alpha=0.7)
    ax2.set_yticks(y_cov)
    ax2.set_yticklabels([nice_cov.get(c, c) for c in smd_df["covariate"]], color=TEXT, fontsize=9.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Absolute Standardized Mean Difference |SMD|")
    ax2.set_title("Covariate Balance Love Plot (Before vs After PSM)", color=EMERALD, fontsize=11.5)
    ax2.legend(frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.5, loc="lower right")
    ax2.grid(True, axis="x", ls=":")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "04_psm_propensity_love_plot.png", facecolor=BG)
    plt.close()

    # =========================================================================
    # FIG 5: Causal Substitution ATT Forest Plot (PSM-DiD + IPW + Placebo)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=200)
    fig.suptitle("Causal Effect of Proactive Early Substitutions (46'–68') — PSM-DiD & Doubly-Robust IPW",
                 fontsize=13.5, fontweight="bold", color=TEXT, y=0.98)

    # Split into Tempo/Territory (large scale) and xG Diff / Placebo (xG scale)
    tempo = att_df[att_df["outcome"].isin(["did_press_p30", "did_f3_p30", "did_field_tilt"])].reset_index(drop=True)
    xg_part = att_df[att_df["outcome"].isin(["did_xg_diff_p30", "placebo_did_xg_p30"])].reset_index(drop=True)

    for ax, sub_df, title, col_main in [
        (ax1, tempo, "Post-68' Tempo & Territory ATT (±95% Bootstrap CI)", EMERALD),
        (ax2, xg_part, "Net xG Diff ATT vs Pre-Trend Placebo Check (±95% CI)", CYAN),
    ]:
        y_i = np.arange(len(sub_df))
        ax.axvline(0, color=GOLD, ls="--", lw=1.4)
        for i, r in sub_df.iterrows():
            c_pt = VIOLET if "Placebo" in r["label"] else col_main
            ax.plot([r["ci95_low"], r["ci95_high"]], [i, i], color=c_pt, lw=3.2, alpha=0.85)
            ax.scatter(r["psm_did_att"], i, s=110, color=c_pt, zorder=5, label="PSM-DiD ATT" if i == 0 else None)
            ax.scatter(r["ipw_att"], i + 0.16, s=65, color=GOLD, marker="^", zorder=5, label="IPW-ATT" if i == 0 else None)
            ax.scatter(r["naive_diff"], i - 0.16, s=55, color=ROSE, marker="x", zorder=5, label="Naive Raw Diff" if i == 0 else None)
            ax.text(r["ci95_high"] + 0.04 * (sub_df["ci95_high"].max() - sub_df["ci95_low"].min() + 0.2), i,
                    f"{r['psm_did_att']:+.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}]",
                    va="center", fontsize=9, fontweight="bold", color=TEXT)
        ax.set_yticks(y_i)
        ax.set_yticklabels(sub_df["label"], color=TEXT, fontsize=9.5, fontweight="bold")
        ax.invert_yaxis()
        ax.set_ylim(len(sub_df) - 0.35, -0.55)
        span = max(0.3, sub_df["ci95_high"].max() - sub_df["ci95_low"].min())
        ax.set_xlim(sub_df["ci95_low"].min() - 0.25 * span, sub_df["ci95_high"].max() + 0.85 * span)
        ax.set_title(title, color=col_main, fontsize=11)
        ax.set_xlabel("Estimated Treatment Effect (ATT)")
        ax.legend(frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.5, loc="lower right")
        ax.grid(True, axis="x", ls=":")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "05_causal_sub_did_att_forest.png", facecolor=BG)
    plt.close()

    # =========================================================================
    # FIG 6: Score-State Tactical Elasticity (Trailing vs Level vs Leading)
    # =========================================================================
    ss_grp = df_ss.groupby("score_bucket").agg(
        minutes=("minutes", "sum"),
        xg=("xg", "sum"),
        press=("press", "sum"),
        f3_passes=("f3_passes", "sum"),
        opp_f3_passes=("opp_f3_passes", "sum"),
        passes=("passes", "sum"),
        long_passes=("long_passes", "sum"),
    ).reset_index()
    ss_grp["xg_p90"] = 90.0 * ss_grp["xg"] / ss_grp["minutes"]
    ss_grp["press_p90"] = 90.0 * ss_grp["press"] / ss_grp["minutes"]
    ss_grp["field_tilt"] = 100.0 * ss_grp["f3_passes"] / (ss_grp["f3_passes"] + ss_grp["opp_f3_passes"])
    ss_grp["long_share"] = 100.0 * ss_grp["long_passes"] / ss_grp["passes"]
    ss_labels = {-2: "Trail -2+", -1: "Trail -1", 0: "Level 0", 1: "Lead +1", 2: "Lead +2+"}
    ss_grp["state"] = ss_grp["score_bucket"].map(ss_labels)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=200)
    fig.suptitle("Game-State Tactical Elasticity — How Live Score Differential Reshapes Strategy (149 Matches)",
                 fontsize=13.5, fontweight="bold", color=TEXT, y=0.98)
    bar_cols = [ROSE, "#FB7185", CYAN, "#34D399", EMERALD]
    for ax, col, title, fmt in [
        (axes[0], "field_tilt", "Final-Third Field Tilt (%)", "{:.1f}%"),
        (axes[1], "xg_p90", "Expected Goals Rate (xG / 90)", "{:.2f}"),
        (axes[2], "long_share", "Direct Long-Ball Pass Share (%)", "{:.1f}%"),
    ]:
        bars = ax.bar(ss_grp["state"], ss_grp[col], color=bar_cols, width=0.62, alpha=0.92)
        for b, v in zip(bars, ss_grp[col]):
            ax.text(b.get_x() + b.get_width()/2, v + 0.025 * ss_grp[col].max(), fmt.format(v),
                    ha="center", va="bottom", color=TEXT, fontsize=9.5, fontweight="bold")
        ax.set_title(title, color=CYAN, fontsize=11)
        ax.set_ylim(0, ss_grp[col].max() * 1.18)
        ax.grid(True, axis="y", ls=":")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "06_score_state_tactical_elasticity.png", facecolor=BG)
    plt.close()

    # =========================================================================
    # FIG 7: Substitution Timing Curve (When Do Managers Sub & How Output Shifts)
    # =========================================================================
    sub_bins = pd.cut(df_tm["first_sub_min"], bins=[44, 58, 65, 72, 82, 100],
                      labels=["46–58'", "59–65'", "66–72'", "73–82'", "83+' / None"])
    tm_win = df_tm.assign(sub_window=sub_bins).groupby("sub_window", observed=False).agg(
        n=("match_id", "count"),
        did_press=("did_press_p30", "mean"),
        did_ft=("did_field_tilt", "mean"),
        did_xg=("did_xg_diff_p30", "mean"),
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.3), dpi=200)
    fig.suptitle("Substitution Timing Optimization — First Tactical Sub Window vs Post-68' Performance Shift",
                 fontsize=13.5, fontweight="bold", color=TEXT, y=0.98)

    sub_hist_mins = df_subs[(df_subs["minute"] >= 45) & (df_subs["minute"] <= 95)]["minute"]
    ax1.hist(sub_hist_mins, bins=np.arange(45, 96, 2), color=VIOLET, alpha=0.85, edgecolor=BG)
    ax1.axvline(sub_hist_mins.median(), color=GOLD, ls="--", lw=2.0, label=f"Median 2nd-Half Sub: {sub_hist_mins.median():.1f}'")
    ax1.set_xlabel("Substitution Minute")
    ax1.set_ylabel("Number of Substitutions")
    ax1.set_title(f"Distribution of Second-Half Substitutions (n={len(sub_hist_mins)})", color=VIOLET, fontsize=11)
    ax1.legend(frameon=True, facecolor=PANEL, edgecolor=GRID)
    ax1.grid(True, ls=":")

    x_w = np.arange(len(tm_win))
    ax2.plot(x_w, tm_win["did_ft"], marker="o", ms=9, lw=2.6, color=EMERALD, label="Δ Field Tilt % (Post-68' vs Pre-55')")
    ax2.plot(x_w, tm_win["did_press"], marker="s", ms=8, lw=2.4, color=CYAN, label="Δ Pressures / 30m")
    ax2.axhline(0, color=MUTED, ls="--", lw=1.1)
    for i, r in tm_win.iterrows():
        ax2.text(i, r["did_ft"] + 0.6, f"{r['did_ft']:+.1f}%\n(n={int(r['n'])})", ha="center", va="bottom", fontsize=8.5, color=EMERALD, fontweight="bold")
    ax2.set_xticks(x_w)
    ax2.set_xticklabels(tm_win["sub_window"].astype(str), color=TEXT, fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("First Second-Half Tactical Sub Window")
    ax2.set_ylabel("Change From Pre-55' Baseline")
    ax2.set_title("Post-68' Territorial & Pressing Lift by First-Sub Timing", color=EMERALD, fontsize=11)
    ax2.legend(frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.5, loc="lower left")
    ax2.grid(True, ls=":")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "07_sub_timing_window_impact.png", facecolor=BG)
    plt.close()

    # =========================================================================
    # FIG 8: HiGHS MILP Optimal Starting XIs Pitch Tactical Boards (4-3-3 vs 3-4-2-1)
    # =========================================================================
    def draw_vertical_pitch(ax):
        ax.set_facecolor("#07120E")
        ax.set_xlim(0, 80); ax.set_ylim(0, 120)
        lc = "#2D5A47"
        ax.add_patch(patches.Rectangle((2, 2), 76, 116, fill=False, ec=lc, lw=1.6))
        ax.plot([2, 78], [60, 60], color=lc, lw=1.4)
        ax.add_patch(patches.Circle((40, 60), 9.15, fill=False, ec=lc, lw=1.4))
        ax.add_patch(patches.Rectangle((18, 2), 44, 18, fill=False, ec=lc, lw=1.4))
        ax.add_patch(patches.Rectangle((18, 100), 44, 18, fill=False, ec=lc, lw=1.4))
        ax.set_xticks([]); ax.set_yticks([])

    coords_map = {
        "4-3-3": {
            "CB": [(27, 24), (53, 24)],
            "FB": [(12, 39), (68, 39)],
            "CM": [(40, 52), (22, 67), (58, 67)],
            "AM/W": [(16, 92), (64, 92)],
            "CF": [(40, 105)],
        },
        "3-4-2-1": {
            "CB": [(19, 24), (40, 21), (61, 24)],
            "FB": [(11, 56), (69, 56)],
            "CM": [(30, 50), (50, 50)],
            "AM/W": [(24, 83), (56, 83)],
            "CF": [(40, 105)],
        },
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7.6), dpi=200)
    fig.suptitle("Exact 0-1 MILP (HiGHS) Optimal Starting XIs — Max VAEP + 0.5xT (Max 2/Team, ≥78% Pass Acc, ≥420 Avg Min)",
                 fontsize=13, fontweight="bold", color=TEXT, y=0.98)

    role_color = {"CB": CYAN, "FB": VIOLET, "CM": GOLD, "AM/W": EMERALD, "CF": ROSE}
    for ax, fname in [(ax1, "4-3-3"), (ax2, "3-4-2-1")]:
        draw_vertical_pitch(ax)
        xi = optimal_xis[fname]
        tot_vaep = xi["vaep_p90"].sum()
        tot_xt = xi["total_xt_p90"].sum()
        ax.set_title(f"Optimal {fname}  |  Σ VAEP/90 = {tot_vaep:.2f}  ·  Σ xT/90 = {tot_xt:.2f}",
                     color=EMERALD if fname == "4-3-3" else CYAN, fontsize=11.5, pad=10)
        for role, pts in coords_map[fname].items():
            sub_r = xi[xi["role_bucket"] == role].sort_values("total_score", ascending=False).reset_index(drop=True)
            for idx_p, (px, py) in enumerate(pts):
                if idx_p >= len(sub_r):
                    continue
                row = sub_r.iloc[idx_p]
                c = role_color[role]
                ax.scatter(px, py, s=420, color=c, edgecolors=TEXT, linewidth=2.0, zorder=5)
                ax.text(px, py, role, ha="center", va="center", color="#000000", fontsize=7.5, fontweight="bold", zorder=6)
                lbl = f"{row['clean_name']}\n({row['team'][:3].upper()} · V:{row['vaep_p90']:.2f} xT:{row['total_xt_p90']:.2f})"
                ax.text(px, py - 6.2, lbl, ha="center", va="top", color=TEXT, fontsize=8.3, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.28", facecolor="#0B111E", edgecolor=c, alpha=0.92, lw=1.0), zorder=7)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG_DIR / "08_milp_optimal_xi_pitch_433_3421.png", facecolor=BG)
    plt.close()

    # =========================================================================
    # FIG 9: Exact 18-Point MILP Pareto Frontier (Attacking Value vs Defensive Security)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4), dpi=200)
    fig.suptitle("Multi-Objective MILP Pareto Frontier — Attacking Threat vs Defensive Stability Across Formations",
                 fontsize=13.5, fontweight="bold", color=TEXT, y=0.98)

    f_styles = {"4-3-3": (EMERALD, "o"), "3-4-2-1": (CYAN, "s"), "4-2-3-1": (GOLD, "^")}
    for fname, (col, mk) in f_styles.items():
        sub = df_pareto[df_pareto["formation"] == fname].drop_duplicates(subset=["sum_off_score", "sum_def_score"]).sort_values("sum_def_score")
        ax1.plot(sub["sum_def_score"], sub["sum_off_score"], marker=mk, ms=7.5, lw=2.3, color=col, label=f"{fname} Pareto Frontier")
    ax1.set_xlabel("Collective Defensive Security Score (Σ Def VAEP + Retention Bonus)")
    ax1.set_ylabel("Collective Attacking Threat (Σ Off VAEP + 0.5·xT / 90)")
    ax1.set_title("Attack vs Defense Exact MILP Efficiency Frontier", color=EMERALD, fontsize=11.5)
    ax1.legend(frameon=True, facecolor=PANEL, edgecolor=GRID)
    ax1.grid(True, ls=":")

    # Right: Formation comparison bar chart at balanced weight (w=0.25)
    f_names = list(optimal_xis.keys())
    v_totals = [optimal_xis[f]["vaep_p90"].sum() for f in f_names]
    xt_totals = [optimal_xis[f]["total_xt_p90"].sum() for f in f_names]
    x_f = np.arange(len(f_names))
    ax2.bar(x_f - 0.19, v_totals, 0.36, color=EMERALD, label="Σ Net VAEP / 90")
    ax2.bar(x_f + 0.19, xt_totals, 0.36, color=CYAN, label="Σ Open-Play xT / 90")
    for i, (vv, xx) in enumerate(zip(v_totals, xt_totals)):
        ax2.text(i - 0.19, vv + 0.12, f"{vv:.2f}", ha="center", color=TEXT, fontweight="bold", fontsize=9.5)
        ax2.text(i + 0.19, xx + 0.12, f"{xx:.2f}", ha="center", color=TEXT, fontweight="bold", fontsize=9.5)
    ax2.set_xticks(x_f); ax2.set_xticklabels(f_names, color=TEXT, fontsize=11, fontweight="bold")
    ax2.set_ylabel("Collective 10-Man Outfield Value / 90")
    ax2.set_title("Optimal Starting XI Output by Tactical Formation", color=CYAN, fontsize=11.5)
    ax2.set_ylim(0, max(v_totals) * 1.22)
    ax2.legend(frameon=True, facecolor=PANEL, edgecolor=GRID)
    ax2.grid(True, axis="y", ls=":")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "09_milp_pareto_frontier_attack_defense.png", facecolor=BG)
    plt.close()

    # =========================================================================
    # FIG 10: Real "Super-Sub" Impact Leaderboard (Min 60 Sub Minutes)
    # =========================================================================
    subs_only = df_stints[(df_stints["is_starter"] == 0) & (df_stints["is_gk"] == 0)].copy()
    sub_lb = subs_only.groupby(["player_id", "player_name", "team"]).agg(
        sub_apps=("match_id", "count"),
        sub_mins=("total_sub_mins", "sum"),
        sub_actions=("total_sub_actions", "sum"),
        sub_press=("total_sub_press", "sum"),
        sub_prog=("total_sub_prog", "sum"),
        sub_shots=("total_sub_shots", "sum"),
        sub_xg=("total_sub_xg", "sum"),
        sub_goals=("total_sub_goals", "sum"),
    ).reset_index()
    sub_lb = sub_lb[(sub_lb["sub_mins"] >= 60.0) & (sub_lb["sub_apps"] >= 2)].copy()
    sub_lb["clean_name"] = sub_lb["player_name"].apply(clean_name)
    sub_lb["xg_p30"] = 30.0 * sub_lb["sub_xg"] / sub_lb["sub_mins"]
    sub_lb["press_p30"] = 30.0 * sub_lb["sub_press"] / sub_lb["sub_mins"]
    sub_lb["prog_p30"] = 30.0 * sub_lb["sub_prog"] / sub_lb["sub_mins"]
    # Super-Sub Composite Impact Index (standardized z-blend of xG/30 + Prog/30 + Press/30)
    for col in ["xg_p30", "prog_p30", "press_p30"]:
        sub_lb[f"z_{col}"] = (sub_lb[col] - sub_lb[col].mean()) / (sub_lb[col].std() + 1e-9)
    sub_lb["super_sub_index"] = 0.55 * sub_lb["z_xg_p30"] + 0.25 * sub_lb["z_prog_p30"] + 0.20 * sub_lb["z_press_p30"]
    sub_lb = sub_lb.sort_values("super_sub_index", ascending=False).reset_index(drop=True)
    top15_sub = sub_lb.head(15)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), dpi=200)
    fig.suptitle(f"Super-Sub Impact Leaderboard — Highest Impact Substitutes (n={len(sub_lb)} Players, ≥60 Sub Min)",
                 fontsize=13.5, fontweight="bold", color=TEXT, y=0.98)

    y_s = np.arange(len(top15_sub))
    ax1.barh(y_s, top15_sub["xg_p30"], color=EMERALD, height=0.62, alpha=0.92)
    ax1.set_yticks(y_s)
    ax1.set_yticklabels([f"{r.clean_name} ({r.team[:3].upper()})" for r in top15_sub.itertuples()],
                        color=TEXT, fontsize=9.2, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Expected Goals per 30 Sub Minutes (xG / 30m)")
    ax1.set_title("Top-15 Super-Subs: Direct Threat Rate (xG / 30m)", color=EMERALD, fontsize=11)
    for i, r in enumerate(top15_sub.itertuples()):
        ax1.text(r.xg_p30 + 0.015, i, f"{r.xg_p30:.2f} xG/30m ({int(r.sub_goals)}G · {int(r.sub_mins)}m)",
                 va="center", color=TEXT, fontsize=8.5, fontweight="bold")
    ax1.set_xlim(0, top15_sub["xg_p30"].max() * 1.48)
    ax1.grid(True, axis="x", ls=":")

    ax2.scatter(sub_lb["press_p30"], sub_lb["xg_p30"], s=np.clip(sub_lb["sub_mins"]*0.65, 25, 160),
                color=CYAN, alpha=0.45, edgecolors="none")
    hl = top15_sub.head(8)
    ax2.scatter(hl["press_p30"], hl["xg_p30"], s=110, color=GOLD, edgecolors=TEXT, lw=1.2, zorder=5)
    offsets = [(6, 5), (6, -10), (6, 5), (-55, 6), (6, 5), (6, -10), (6, 5), (-55, -10)]
    for idx_h, r in enumerate(hl.itertuples()):
        ox, oy = offsets[idx_h % len(offsets)]
        ax2.annotate(r.clean_name, (r.press_p30, r.xg_p30), xytext=(ox, oy),
                     textcoords="offset points", color=TEXT, fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("Pressing Intensity as Sub (Pressures / 30m)")
    ax2.set_ylabel("Goal Threat as Sub (xG / 30m)")
    ax2.set_title("Super-Sub Archetypes: Pressing Spark vs Box Finisher", color=GOLD, fontsize=11)
    ax2.grid(True, ls=":")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "10_super_sub_impact_leaderboard.png", facecolor=BG)
    plt.close()

    return df_fresh, ss_grp, sub_lb


def main():
    print("1) Parsing all 149 StatsBomb match JSONs for minute-by-minute fatigue, stints, subs & score states...")
    df_min, df_stints, df_tm, df_ss, df_subs, df_pos = parse_all_149_matches()
    print(f"   Parsed {len(df_tm)} team-matches, {len(df_subs)} substitutions, {len(df_stints)} player stints.")

    print("2) Running Causal Propensity Score Matching (PSM) + Difference-in-Differences (DiD) + IPW...")
    df_tm, smd_df, att_df, n_matched = run_causal_psm_did(df_tm)
    print(f"   Matched {n_matched} treated-control team-match pairs; max post-PSM |SMD| = {smd_df['smd_after'].abs().max():.3f}")

    print("3) Solving Exact 0-1 Mixed-Integer Linear Program (SciPy HiGHS MILP) across 358 real players...")
    vaep_df = pd.read_csv(VAEP_CSV)
    df_players, optimal_xis, df_pareto = run_milp_squad_optimizer(vaep_df, df_stints)
    for fname, xi in optimal_xis.items():
        print(f"   Optimal {fname}: sum VAEP/90 = {xi['vaep_p90'].sum():.3f}, sum xT/90 = {xi['total_xt_p90'].sum():.3f}")

    print("4) Rendering all 10 AMOLED high-DPI figures...")
    df_fresh, ss_grp, sub_lb = make_all_10_visuals(
        df_min, df_stints, df_tm, df_ss, df_subs, df_pos, smd_df, att_df, df_players, optimal_xis, df_pareto
    )

    # Save structured outputs
    df_min.to_csv(OUT_DIR / "minute_fatigue_curves.csv", index=False)
    df_tm.to_csv(OUT_DIR / "causal_sub_team_matches.csv", index=False)
    smd_df.to_csv(OUT_DIR / "psm_covariate_balance.csv", index=False)
    att_df.to_csv(OUT_DIR / "causal_sub_att_results.csv", index=False)
    df_pareto.to_csv(OUT_DIR / "milp_pareto_frontier.csv", index=False)
    sub_lb.to_csv(OUT_DIR / "super_sub_leaderboard.csv", index=False)
    pd.concat(optimal_xis.values(), ignore_index=True).to_csv(OUT_DIR / "milp_optimal_xis.csv", index=False)

    # Summary fatigue drop: 0-15' vs 75-90'
    f_open = df_min[df_min["minute"] <= 15]
    f_late = df_min[df_min["minute"] >= 76]
    press_drop_pct = 100.0 * (f_late["pressures_per_match_min"].mean() - f_open["pressures_per_match_min"].mean()) / f_open["pressures_per_match_min"].mean()
    act_drop_pct = 100.0 * (f_late["actions_per_match_min"].mean() - f_open["actions_per_match_min"].mean()) / f_open["actions_per_match_min"].mean()

    metrics = {
        "dataset": "Official StatsBomb Open Data — 149 Matches (WC 2022, Euro 2024, Invincible Bayer Leverkusen 23/24)",
        "scale": {
            "matches": 149,
            "team_match_observations": int(len(df_tm)),
            "substitutions_analyzed": int(len(df_subs)),
            "player_stints": int(len(df_stints)),
            "eligible_milp_players": int(len(df_players)),
            "super_sub_eligible_players": int(len(sub_lb)),
        },
        "fatigue_decay": {
            "open_15m_press_per_min": round(float(f_open["pressures_per_match_min"].mean()), 3),
            "late_15m_press_per_min": round(float(f_late["pressures_per_match_min"].mean()), 3),
            "press_decay_pct_open_to_late": round(float(press_drop_pct), 2),
            "actions_decay_pct_open_to_late": round(float(act_drop_pct), 2),
            "fresh_subs_vs_starters": df_fresh.to_dict(orient="records"),
        },
        "causal_substitutions": {
            "treated_early_subs_46_68": int(df_tm["treated_early_sub"].sum()),
            "control_late_or_none": int((df_tm["treated_early_sub"] == 0).sum()),
            "psm_matched_pairs": int(n_matched),
            "max_abs_smd_before": round(float(smd_df["smd_before"].abs().max()), 4),
            "max_abs_smd_after": round(float(smd_df["smd_after"].abs().max()), 4),
            "att_estimates": att_df.to_dict(orient="records"),
        },
        "score_state_elasticity": ss_grp[["state", "minutes", "field_tilt", "xg_p90", "press_p90", "long_share"]].round(3).to_dict(orient="records"),
        "milp_squad_optimizer": {
            fname: {
                "sum_vaep_p90": round(float(xi["vaep_p90"].sum()), 4),
                "sum_xt_p90": round(float(xi["total_xt_p90"].sum()), 4),
                "avg_pass_comp_pct": round(float(xi["pass_comp_pct"].mean()), 2),
                "avg_minutes": round(float(xi["minutes"].mean()), 1),
                "players": xi[["clean_name", "team", "role_bucket", "vaep_p90", "total_xt_p90", "pass_comp_pct", "minutes"]].to_dict(orient="records"),
            }
            for fname, xi in optimal_xis.items()
        },
        "top10_super_subs": sub_lb.head(10)[["clean_name", "team", "sub_apps", "sub_mins", "xg_p30", "press_p30", "sub_goals", "super_sub_index"]].round(3).to_dict(orient="records"),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Compact dashboard_data.json for interactive GitHub Pages Web App
    dash = {
        "metrics": metrics,
        "minute_curve": df_min[["minute", "actions_per_match_min", "pressures_per_match_min", "pass_comp_pct"]].round(3).to_dict(orient="records"),
        "pareto": df_pareto.to_dict(orient="records"),
        "milp_pool": df_players[["clean_name", "team", "role_bucket", "minutes", "vaep_p90", "vaep_off_p90", "vaep_def_p90", "total_xt_p90", "pass_comp_pct"]].round(4).to_dict(orient="records"),
        "super_subs": sub_lb.head(40)[["clean_name", "team", "sub_apps", "sub_mins", "xg_p30", "press_p30", "prog_p30", "sub_goals", "super_sub_index"]].round(3).to_dict(orient="records"),
    }
    (DOCS_DIR / "dashboard_data.json").write_text(json.dumps(dash, indent=2), encoding="utf-8")
    print("ALL DONE! 10 AMOLED figures + metrics.json + dashboard_data.json generated.")


if __name__ == "__main__":
    main()
