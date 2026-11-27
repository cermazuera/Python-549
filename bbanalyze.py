import pandas as pd
import numpy as np


#%% Read the baseball data
def read_data(filename='baseball.csv'):
    bbdat = pd.read_csv(filename)

    # The first column is rowid so I want to drop it
    extra = [col for col in bbdat.columns if col.startswith('Unnamed') or col == 'rowid']
    bbdat = bbdat.drop(columns=extra)

    # Store the text columns as object
    text_cols = ['id', 'team', 'lg']
    bbdat[text_cols] = bbdat[text_cols].astype(object)
    return bbdat


#%% what the data set looks like
def data_info(bbdat):
    # Columns, data types, and non-null counts
    print(bbdat.info())

    # First and last rows
    print(bbdat.head())
    print(bbdat.tail())

    # Shape and column names
    print(f'Rows: {bbdat.shape[0]}')
    print(f'Columns: {bbdat.shape[1]}')
    print(list(bbdat.columns))

    # Missing values in each column
    # isna gives a DataFrame, and sum counts the True values in each column
    print(bbdat.isna().sum())
    print(f'\nContains missing values: {np.any(bbdat.isna())}')

    # Unique players, teams, and leagues
    print(f"Unique players: {bbdat['id'].nunique()}")
    print(f"Unique teams: {bbdat['team'].nunique()}")
    print(f"Leagues: {list(bbdat['lg'].unique())}")


#%% Describe: summary statistics
def data_describe(bbdat):
    # Summary statistics for the main batting columns
    print(bbdat[['g', 'ab', 'h', 'hr', 'sb', 'bb', 'so']].describe())

    # NumPy summary of season home runs
    hr = np.array(bbdat['hr'])
    print(f'Total home runs: {hr.sum()}')
    print(f'Average home runs per season: {round(hr.mean(), 2)}')
    print(f'Most home runs in a season: {hr.max()}')
    print(f"Hit by: {bbdat.loc[hr.argmax(), 'id']} in {bbdat.loc[hr.argmax(), 'year']}")

    # Logical indexing: how many seasons had 40+ home runs?
    print(f'Seasons with 40+ home runs: {len(hr[hr >= 40])}')


#%% bb: complete cases only, plus obp and pab columns
def make_bb(bbdat):
    bb = bbdat.dropna()

    # On base percentage: (h + bb + hbp) / (ab + bb + hbp)
    obp = pd.Series((bb['h'] + bb['bb'] + bb['hbp']) /
                    (bb['ab'] + bb['bb'] + bb['hbp']), name='obp')

    # Productive at bats: (h + bb + hbp + sf + sh) / (ab + bb + hbp + sf + sh)
    pab = pd.Series((bb['h'] + bb['bb'] + bb['hbp'] + bb['sf'] + bb['sh']) /
                    (bb['ab'] + bb['bb'] + bb['hbp'] + bb['sf'] + bb['sh']), name='pab')

    # Dividing by 0 gives NaN (0/0) or inf (x/0). Replace inf with NaN
    obp = obp.replace([np.inf, -np.inf], np.nan)
    pab = pab.replace([np.inf, -np.inf], np.nan)

    # Add the new columns with concat (axis=1 adds columns)
    return pd.concat([bb, obp, pab], axis=1)


#%% nl and al: league subset with player and team counts
def league_subset(bb, league):
    dat = bb.query(f'lg == "{league}"')
    return {'dat': dat,
            'players': dat['id'].nunique(),
            'teams': dat['team'].nunique()}


#%% Records helper: record holder (id) and record value for a Series
# whose index is the player id
def record(stat):
    return {'id': stat.idxmax(), 'value': stat.max()}


#%% Records: 14 career records (players with 50+ career at bats)
def career_records(bb):
    # Career totals for each player
    career = bb[['id', 'g', 'ab', 'h', 'hr', 'sb', 'so', 'bb', 'hbp', 'sh', 'sf']] \
        .groupby(['id']).sum()

    # Only players with 50 or more career at bats
    career = career.query('ab >= 50')

    # Career obp, pab, and plate appearances from the career totals
    career_obp = (career['h'] + career['bb'] + career['hbp']) / \
                 (career['ab'] + career['bb'] + career['hbp'])
    career_pab = (career['h'] + career['bb'] + career['hbp'] + career['sf'] + career['sh']) / \
                 (career['ab'] + career['bb'] + career['hbp'] + career['sf'] + career['sh'])
    career_pa = career['ab'] + career['bb'] + career['hbp'] + career['sh'] + career['sf']

    return {'obp': record(career_obp),
            'pab': record(career_pab),
            'hr': record(career['hr']),
            'hrp': record(career['hr'] / career['ab']),
            'h': record(career['h']),
            'hp': record(career['h'] / career['ab']),
            'sb': record(career['sb']),
            'sbp': record(career['sb'] / career['ab']),
            'so': record(career['so']),
            'sop': record(career['so'] / career['ab']),
            'sopa': record(career['so'] / career_pa),
            'bb': record(career['bb']),
            'bbp': record(career['bb'] / career['ab']),
            'g': record(career['g'])}


#%% Main function: runs each step in order and returns one dictionary
def bbanalyze(filename='baseball.csv'):
    bbdat = read_data(filename)
    data_info(bbdat)
    data_describe(bbdat)

    bb = make_bb(bbdat)

    # Blank leagues ("") are read in as NaN, and nunique skips NaN
    results = {'record.count': bbdat.shape[0],
               'complete.cases': bbdat.dropna().shape[0],
               'years': (int(bbdat['year'].min()), int(bbdat['year'].max())),
               'player.count': bbdat['id'].nunique(),
               'team.count': bbdat['team'].nunique(),
               'league.count': bbdat['lg'].nunique(),
               'bb': bb,
               'nl': league_subset(bb, 'NL'),
               'al': league_subset(bb, 'AL'),
               'records': career_records(bb)}

    return results