/**
 * redis-client.ts
 * Redis connection + rate limiting helper.
 * Gracefully degrades — if Redis is unavailable, rate limiting is bypassed.
 */

import { createClient } from 'redis';

type RedisClient = ReturnType<typeof createClient>;

let client: RedisClient | null = null;
let redisReady = false;

export async function initRedis(): Promise<boolean> {
  try {
    client = createClient({ url: process.env.REDIS_URL || 'redis://localhost:6379' });
    client.on('error', (err) => console.warn('[Redis] Client error:', err.message));
    await client.connect();
    redisReady = true;
    console.log('[Redis] Connected');
    return true;
  } catch (err: any) {
    console.warn(`[Redis] Unavailable — ${err.message}`);
    console.warn('[Redis] Rate limiting will be skipped.');
    return false;
  }
}

export function isRedisReady(): boolean {
  return redisReady;
}

/**
 * Sliding-window rate limiter.
 * @param key      Unique key (e.g. "ratelimit:onboard:192.168.1.1")
 * @param limit    Max requests allowed in the window
 * @param windowSecs  Window size in seconds
 */
export async function checkRateLimit(
  key: string,
  limit  = 5,
  windowSecs = 900 // 15 minutes
): Promise<{ allowed: boolean; count: number; resetIn: number }> {
  if (!client || !redisReady) {
    return { allowed: true, count: 0, resetIn: 0 };
  }

  const count   = await client.incr(key);
  if (count === 1) {
    await client.expire(key, windowSecs);
  }
  const ttl     = await client.ttl(key);
  const allowed = count <= limit;
  return { allowed, count, resetIn: ttl };
}

export function getRedisClient(): RedisClient | null {
  return client;
}
