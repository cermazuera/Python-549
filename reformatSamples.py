#%%
import pandas as pd

#%% reformatSamples takes  sample data (one observation per row) and
#   denormalizes it so each sample is a single row: sample, obs.1, obs.2, ...

def reformatSamples(samples):

    # Verify that every sample has the same number of observations.
    # value_counts gives us the number of rows for each sample number; if there's
    # more than one unique count, the samples are not all the same size.
    obs_counts = samples['sample'].value_counts()
    if obs_counts.nunique() != 1:
        return None

    # Work on a copy so we don't change the caller's DataFrame
    work = samples[['sample', 'diameter']].copy()

    # Number the observations within each sample (1, 2, ..., n). cumcount counts the
    # rows within each group starting at 0, so we add 1.
    work['obs'] = work.groupby('sample').cumcount() + 1

    # Create the multi-index (sample, obs), then unstack the observations into columns
    work.index = pd.MultiIndex.from_frame(work[['sample', 'obs']])
    flattened = work['diameter'].unstack()

    # Rename the observation columns to obs.1, obs.2, ... and remove the 'obs' axis label
    flattened.columns = [f'obs.{c}' for c in flattened.columns]

    # Move sample out of the row index and back into a regular column
    reformatted = flattened.reset_index()
    reformatted.index = range(1, len(reformatted) + 1)
    return reformatted


#%% read the piston rings data and look at the reformatted table.

if __name__ == '__main__':
    rings = pd.read_csv('./pistonrings.csv')

    print('Before (one observation per row):')
    print(rings.head(10))

    reformatted = reformatSamples(rings)

    print('\nAfter (one sample per row):')
    print(reformatted.to_string(index=False))