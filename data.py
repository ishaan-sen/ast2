import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64] 

@dataclasses.dataclass
class ModelInputs:

    #Season
    carryover: FloatArray #Parameter 1: Share of strength carried into next season (SP+)
    offseasonChange: FloatArray #Parameter 2: Beginning of season uncertianty (SP+)

    #Game
    margin: FloatArray #Point difference at end of game
    site: FloatArray #Parameter 3: site; home (1), away (-1), neutral (0)
    opponentELO: FloatArray #Parameter 4: ELO rating of the opposing team (from data)
    longRunStrength: FloatArray #Parameter 5: Long-run average team strength (SP+)
    gameNoise: FloatArray #Parameter 6: Overall game noise, variance


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    games = pd.read_csv(data_dir / "fbsGamesDataCSV.csv")
    seasons = pd.read_csv(data_dir / "fbsSeasonsDataCSV.csv")

    # format imported dates
    games["date"] = pd.to_datetime(games["date"], format="%m/%d/%Y")

    games = games.sort_values(["date", "game_id"]).reset_index(drop=True)

    # remove unplayed games
    unplayed = games["margin"].isna()
    upcoming = games[unplayed & (games["season"] == games["season"].max())]
    games = games[~unplayed]

    return games, upcoming, seasons


# generate a ModelInputs from the dataframes we get from load_data
def build_inputs(
    games: pd.DataFrame, upcoming: pd.DataFrame, seasons: pd.DataFrame
) -> ModelInputs:

    margin = games["margin"].to_numpy(dtype=np.float64)

    # assume every game is a home game for now (represented as 1)
    site = np.ones(len(games))

    opp_elo = games["away_pregame_elo"]
    opponentELO = opp_elo.fillna(opp_elo.mean()).to_numpy(dtype=np.float64)

    return ModelInputs

