import math
import pandas as pd
import numpy as np

from bbanalyze import bbanalyze

#%% Run bbanalyze to get the results dictionary
results = bbanalyze('baseball.csv')
res_default = bbanalyze()


#%% Test test_bbanalyze_no_default
passed = isinstance(results, dict) and isinstance(res_default, dict) and len(results) == len(res_default)
print(f'test_bbanalyze_no_default passed: {passed}')
if not passed:
    print('failed test_bbanalyze_no_default test')


#%% Test test_record_count
rc = results.get('record.count')
passed = isinstance(rc, int) and rc > 0
print(f'test_record_count passed: {passed} (actual={rc})')
if not passed:
    print(f'failed test_record_count: actual={rc}')


#%% Test test_complete_cases
cc = results.get('complete.cases')
passed = isinstance(cc, int) and 0 <= cc <= rc
print(f'test_complete_cases passed: {passed} (actual={cc})')
if not passed:
    print(f'failed test_complete_cases: actual={cc}')


#%% Test test_years
years = results.get('years')
passed = (isinstance(years, tuple) and len(years) == 2 and
          isinstance(years[0], int) and isinstance(years[1], int) and
          years[0] <= years[1])
print(f'test_years passed: {passed} (actual={years})')
if not passed:
    print(f'failed test_years: actual={years}')


#%% Test test_complete_player_count
pc = results.get('player.count')
passed = isinstance(pc, int) and pc > 0
print(f'test_complete_player_count passed: {passed} (actual={pc})')
if not passed:
    print(f'failed test_complete_player_count: actual={pc}')


#%% Test test_complete_team_count
tc = results.get('team.count')
passed = isinstance(tc, int) and tc > 0
print(f'test_complete_team_count passed: {passed} (actual={tc})')
if not passed:
    print(f'failed test_complete_team_count: actual={tc}')


#%% Test test_bb
bb_df = results.get('bb')
passed = (isinstance(bb_df, pd.DataFrame) and
          'obp' in bb_df.columns and 'pab' in bb_df.columns and
          bb_df[['obp', 'pab']].isna().sum().sum() == 0)
print(f'test_bb passed: {passed}')
if not passed:
    print('failed test_bb test')


#%% Test test_nl
nl = results.get('nl')
passed = (isinstance(nl, dict) and 'dat' in nl and
          'players' in nl and 'teams' in nl and
          isinstance(nl['dat'], pd.DataFrame))
print(f'test_nl passed: {passed}')
if not passed:
    print('failed test_nl test')


#%% Test test_al
al = results.get('al')
passed = (isinstance(al, dict) and 'dat' in al and
          'players' in al and 'teams' in al and
          isinstance(al['dat'], pd.DataFrame))
print(f'test_al passed: {passed}')
if not passed:
    print('failed test_al test')


#%% Test test_records
records = results.get('records')
expected_metrics = [
    'obp', 'pab', 'hr', 'hrp', 'h', 'hp',
    'sb', 'sbp', 'so', 'sop', 'sopa', 'bb', 'bbp', 'g'
]
passed_keys = isinstance(records, dict) and all(m in records for m in expected_metrics)
passed_structure = True
if passed_keys:
    for m in expected_metrics:
        rec = records[m]
        if not isinstance(rec, dict) or 'id' not in rec or 'value' not in rec:
            passed_structure = False
            break

passed = passed_keys and passed_structure
print(f'test_records passed: {passed}')
if not passed:
    print('failed test_records test')

