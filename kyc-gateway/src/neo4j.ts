/**
 * neo4j.ts
 * Fraud graph — records User, IPAddress, Device, and Identity nodes.
 * Queries detect: IP reuse, device reuse, and identity number reuse across accounts.
 *
 * Graph schema:
 *   (User)-[:REGISTERED_FROM]->(IPAddress)
 *   (User)-[:USED_DEVICE]    ->(Device)
 *   (User)-[:CLAIMED_ID]     ->(Identity)
 */

import neo4j, { Driver } from 'neo4j-driver';

let driver: Driver | null = null;

export async function initNeo4j(): Promise<boolean> {
  try {
    driver = neo4j.driver(
      process.env.NEO4J_URI      || 'bolt://localhost:7687',
      neo4j.auth.basic(
        process.env.NEO4J_USER   || 'neo4j',
        process.env.NEO4J_PASSWORD || 'secure_password'
      )
    );
    await driver.verifyConnectivity();
    console.log('[Neo4j] Connected — fraud graph ready');
    return true;
  } catch (err: any) {
    console.warn(`[Neo4j] Unavailable — ${err.message}`);
    console.warn('[Neo4j] Fraud graph signals will be skipped.');
    return false;
  }
}

export function isNeo4jReady(): boolean {
  return driver !== null;
}

export interface FraudSignals {
  ipUsedByCount:     number;
  deviceUsedByCount: number;
  idClaimedByCount:  number;
  signals:           string[];
  riskAddition:      number;  // Extra risk points from graph signals
}

/**
 * Query fraud signals BEFORE recording the new user.
 * This checks how many existing accounts share the same IP, device, or identity hash.
 */
export async function queryFraudSignals(params: {
  ip:           string;
  device:       string;
  identityHash: string;
}): Promise<FraudSignals> {
  const empty: FraudSignals = { ipUsedByCount: 0, deviceUsedByCount: 0, idClaimedByCount: 0, signals: [], riskAddition: 0 };
  if (!driver) return empty;

  const session = driver.session();
  try {
    const ipResult = await session.run(
      `OPTIONAL MATCH (ip:IPAddress {value: $ip})<-[:REGISTERED_FROM]-(u:User)
       RETURN count(DISTINCT u) AS cnt`,
      { ip: params.ip }
    );
    const deviceResult = await session.run(
      `OPTIONAL MATCH (d:Device {fingerprint: $device})<-[:USED_DEVICE]-(u:User)
       RETURN count(DISTINCT u) AS cnt`,
      { device: params.device }
    );
    const idResult = await session.run(
      `OPTIONAL MATCH (id:Identity {hash: $identityHash})<-[:CLAIMED_ID]-(u:User)
       RETURN count(DISTINCT u) AS cnt`,
      { identityHash: params.identityHash }
    );

    const ipCount  = ipResult.records[0]?.get('cnt').toNumber()     ?? 0;
    const devCount = deviceResult.records[0]?.get('cnt').toNumber() ?? 0;
    const idCount  = idResult.records[0]?.get('cnt').toNumber()     ?? 0;

    const signals: string[] = [];
    let riskAddition = 0;

    return { ipUsedByCount: ipCount, deviceUsedByCount: devCount, idClaimedByCount: idCount, signals, riskAddition };
  } finally {
    await session.close();
  }
}

/**
 * Write the new user's relationships into the fraud graph.
 * Call this AFTER the user has been saved to PostgreSQL.
 */
export async function recordUserGraph(params: {
  userId:       string;
  mobile:       string;
  ip:           string;
  device:       string;
  identityHash: string;
}): Promise<void> {
  if (!driver) return;

  const session = driver.session();
  try {
    await session.run(
      `MERGE (u:User {id: $userId})
         SET u.mobile = $mobile
       MERGE (ip:IPAddress {value: $ip})
       MERGE (d:Device {fingerprint: $device})
       MERGE (id:Identity {hash: $identityHash})
       MERGE (u)-[:REGISTERED_FROM]->(ip)
       MERGE (u)-[:USED_DEVICE]->(d)
       MERGE (u)-[:CLAIMED_ID]->(id)`,
      params
    );
  } finally {
    await session.close();
  }
}

/**
 * Return top suspicious IPs (used by 3+ distinct users) for admin dashboard.
 */
export async function getTopRiskIPs(limit = 10): Promise<{ ip: string; userCount: number }[]> {
  if (!driver) return [];

  const session = driver.session();
  try {
    const result = await session.run(
      `MATCH (ip:IPAddress)<-[:REGISTERED_FROM]-(u:User)
       WITH ip.value AS ip, count(DISTINCT u) AS userCount
       WHERE userCount >= 2
       RETURN ip, userCount
       ORDER BY userCount DESC
       LIMIT $limit`,
      { limit: neo4j.int(limit) }
    );
    return result.records.map(r => ({ ip: r.get('ip'), userCount: r.get('userCount').toNumber() }));
  } finally {
    await session.close();
  }
}
