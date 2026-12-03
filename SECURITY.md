# Security policy

InfinityRoute is an early local gateway. Keep it bound to loopback unless an authenticated deployment boundary has been reviewed. Use separate, high-entropy gateway and admin keys. Provider keys must be environment variables and must never be committed.

The current MVP does not provide multi-tenant isolation, persistent secret storage, distributed rate limiting, or a security guarantee for Docker or reverse-proxy deployments. Do not expose it to an untrusted network as-is.

Report suspected vulnerabilities privately through the repository owner's GitHub security reporting feature if enabled. Do not include real credentials, prompts, or personal data in public issues.
