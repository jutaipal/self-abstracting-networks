# Follow-up on transfer to new action names

Use the response models already frozen for each apparatus layout, discard the identity ordering, and present the two actions under fresh anonymous IDs. Keep the physical locations of the input channels fixed. There are two possible orderings and the apparatus may additionally have lost any one of its six fields. No word or label may enter the measurement. A query is one joint placement read under both actions (two SC calls).

Choose a mask not present in the six calibration queries. Enumerate placements that separate the sets of predicted answers under the two orderings for *every* zero- or one-channel outage. Minimize the number of illuminated channels and break ties by mask index. Freeze the designs before scoring. If the sets cannot be separated or the answer is unsupported, abstain.

Test both possible orderings for each of the 12 layouts with fresh independent marker strings. Include all single outages and no outage. Compare the first discriminating singleton on identical outages. Separately disable all fields on which fitted supports disagree. This tests transfer on known sensors, not acquisition of the sensor layout for one query. Use ordinary, unmarked SC coherence checks only in the scorer. All assignments are controlled software tests.
