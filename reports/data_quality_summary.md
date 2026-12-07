# SecureMailScope data-quality audit

- Rows: **25**
- Columns after adding DNS outcome fields: **50**
- Unique domains: **25**
- Domains with at least one DNS query error: **1**

## Confirmed live DNS observations

- SPF present: **22**; absent: **2**; unknown: **1**
- DMARC present: **16**; absent: **8**; unknown: **1**
- DMARC policy among records detected: **{'reject': 9, 'none': 7}**

## Notes

- `SERVFAIL` and request-level query failures are treated as unknown, not as missing DNS records.
- `NXDOMAIN` and `NOERROR` with no matching answer remain completed negative observations for the queried name/type.
- August 2026 source snapshots are kept as historical reference metadata; they are not overwritten by the October scan.
- The sample is a pilot (25 domains), not a representative survey of all organisations.
