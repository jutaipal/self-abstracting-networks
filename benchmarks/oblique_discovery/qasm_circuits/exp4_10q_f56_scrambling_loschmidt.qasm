OPENQASM 3.0;
include "stdgates.inc";
// Exp IV: 10-Qubit Observer-Free F56 Scrambling + Loschmidt Recovery
// Target backend: IBM Heron (ibm_torino) or IonQ / Quantinuum
qubit[10] q;
bit[10] c;

// 1. Prepare localized secret bit x on q[0], uniform maximally mixed bath via H on q[1..9]
x q[0];
h q[1];
h q[2];
h q[3];
h q[4];
h q[5];
h q[6];
h q[7];
h q[8];
h q[9];
barrier q;
// Forward local scrambling layer 1
cx q[0], q[1];
cx q[2], q[3];
cx q[4], q[5];
cx q[6], q[7];
cx q[8], q[9];
cx q[1], q[2];
cx q[3], q[4];
cx q[5], q[6];
cx q[7], q[8];
cx q[9], q[0];
// Forward local scrambling layer 2
cx q[0], q[1];
cx q[2], q[3];
cx q[4], q[5];
cx q[6], q[7];
cx q[8], q[9];
cx q[1], q[2];
cx q[3], q[4];
cx q[5], q[6];
cx q[7], q[8];
cx q[9], q[0];
barrier q;
// Loschmidt time-reversal layer 1
cx q[9], q[0];
cx q[7], q[8];
cx q[5], q[6];
cx q[3], q[4];
cx q[1], q[2];
cx q[8], q[9];
cx q[6], q[7];
cx q[4], q[5];
cx q[2], q[3];
cx q[0], q[1];
// Loschmidt time-reversal layer 2
cx q[9], q[0];
cx q[7], q[8];
cx q[5], q[6];
cx q[3], q[4];
cx q[1], q[2];
cx q[8], q[9];
cx q[6], q[7];
cx q[4], q[5];
cx q[2], q[3];
cx q[0], q[1];
barrier q;
c = measure q;
