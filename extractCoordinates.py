#%%
import re
import numpy as np
import pandas as pd

#%% extractCoordinates pulls the latitude and longitude out of coordinate strings
#   like '(-21.2, -113.8)' and returns a DataFrame with station, lat, and lon columns.

def extractCoordinates(dat):

    # Find the required columns, ignoring case. We build a dictionary that maps each
    # lower-case column name to the column's actual name in dat.
    cols = {c.lower(): c for c in dat.columns}

    if 'station' not in cols:
        return -1
    if 'coordinates' not in cols:
        return -2

    station_col = cols['station']
    coord_col = cols['coordinates']

    # Compile the pattern once since we're using it for every station.
    # The pattern finds two numbers (optional minus sign, digits, optional decimals)
    # separated by a comma, and extracts them into named groups lat and lon.
    # Spaces around the numbers/comma are ignored.
    pat = re.compile(r'(?P<lat>-?\d+\.?\d*) *, *(?P<lon>-?\d+\.?\d*)')

    lat = []
    lon = []
    for c in dat[coord_col]:
        match = pat.search(str(c))
        if match:
            # Convert the extracted strings to numeric (float) values
            lat.append(float(match.group('lat')))
            lon.append(float(match.group('lon')))
        else:
            # No coordinates found, missing values
            lat.append(np.nan)
            lon.append(np.nan)

    return pd.DataFrame({'station': list(dat[station_col]),
                         'lat': lat,
                         'lon': lon})

#%% read the coordinates data and look at the extracted latitude/longitude table.


if __name__ == '__main__':
    coords = pd.read_csv('./coordinates.csv')

    print('Before (coordinates as text):')
    print(coords.to_string(index=False))

    extracted = extractCoordinates(coords)

    print('\nAfter (lat and lon as numbers):')
    print(extracted.to_string(index=False))
    print()
    print(extracted.info())
