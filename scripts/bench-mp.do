* Run in a fresh CLI session. Use the same input on upstream and MP builds.
clear all
quietly set obs 1
mata: L = (1::1024) * (1..1024)
mata: A = mod(L, 61)
mata: B = mod(L, 47)

* Warm up once. Time five products without a loop or any output.
mata: C = A * B
timer clear 1
timer on 1
mata: C = A * B
mata: C = A * B
mata: C = A * B
mata: C = A * B
mata: C = A * B
timer off 1

mata: st_numscalar("seconds", timer_value(1)[1])
mata: st_numscalar("checksum", sum(C))
assert scalar(checksum) == 715188626696
display "Session threads " c(processors)
display "Milliseconds per product " %16.9f scalar(seconds) * 1000 / 5
