OPENQASM 3.0;
include "stdgates.inc";
// Exp IV-B: Closed 4-Qubit Sink Saturation Cliff (5 fresh-bit resets)
// Lean 4 InformationWindConservation bound: d <= 4 succeeds, d >= 5 MUST fail!
qubit[5] q; // q[0] = visible target, q[1..4] = isolated finite sink
bit[5] c;

// Step 1: inject fresh information onto q[0], then swap into sink slot
h q[0];
swap q[0], q[1];
barrier q;
// Step 2: inject fresh information onto q[0], then swap into sink slot
h q[0];
swap q[0], q[2];
barrier q;
// Step 3: inject fresh information onto q[0], then swap into sink slot
h q[0];
swap q[0], q[3];
barrier q;
// Step 4: inject fresh information onto q[0], then swap into sink slot
h q[0];
swap q[0], q[4];
barrier q;
// Step 5: inject fresh information onto q[0], then swap into sink slot
h q[0];
swap q[0], q[1];
barrier q;
c = measure q;
