#%%
import os
from fnmatch import fnmatch
import pandas as pd

#%% combineSamples reads every file in path whose filename matches pattern, stacks the
#   samples into a single DataFrame, then splits the samples into
#   control and test DataFrames.

#   pattern defaults to the boiler sample files: boiler_sample_01.csv ... boiler_sample_25.csv
#   (the * matches the 01-25 part of each filename)

def combineSamples(pattern='boiler_sample_*.csv', path='.', control_samples=None):

    # Build the list of matching filenames (os.listdir + fnmatch in a list comprehension).
    # os.listdir returns the names in alphabetical order (01, 02, ..., 25).
    filenames = [f for f in os.listdir(path) if fnmatch(f, pattern)]

    # If control_samples wasn't given, the control sample is 60% of the samples
    # (each file holds one sample, so the number of samples = the number of files)
    if control_samples is None:
        control_samples = int(round(len(filenames) * 0.6))

    rslt = {'pattern': pattern,
            'path': path,
            'control_samples': control_samples,
            'files': len(filenames)}

    # No matching files, don't include filenames, samples, control, or test
    if len(filenames) == 0:
        return rslt

    # Read each file into a DataFrame. The sample number column is unlabeled, so
    # we rename the first column to 'sample'.
    sample_list = []
    for f in filenames:
        sdat = pd.read_csv(os.path.join(path, f))
        sdat = sdat.rename(columns={sdat.columns[0]: 'sample'})
        sample_list.append(sdat)

    # concat with axis=0 adds the rows together. ignore_index=True gives us a fresh
    # sequential row index (0, 1, 2, ...) instead of repeating each file's index.

    samples = pd.concat(sample_list, axis=0, ignore_index=True)
    samples.index = range(1, len(samples) + 1)

    control = samples.iloc[:control_samples].copy()
    test = samples.iloc[control_samples:].copy()

    rslt['filenames'] = filenames
    rslt['samples'] = samples
    rslt['control'] = control
    rslt['test'] = test

    return rslt

#%% combine the boiler sample files and look at the results.


if __name__ == '__main__':
    rslt = combineSamples('boiler_sample_*.csv', path='.')

    print(f"files found: {rslt['files']}")
    print(f"control_samples: {rslt['control_samples']}")

    if rslt['files'] > 0:
        print('\nfilenames:')
        for f in rslt['filenames']:
            print(f)

        print('\nsamples:')
        print(rslt['samples'])
        print('\ncontrol:')
        print(rslt['control'])
        print('\ntest:')
        print(rslt['test'])
