set -e
f=answers.md
test -f $f
grep -q '\$15' $f
grep -q '15%' $f
grep -qi 'business' $f
grep -q '\$29' $f
grep -Eqi '2024-09-01|September 1,? 2024|1 September 2024' $f
