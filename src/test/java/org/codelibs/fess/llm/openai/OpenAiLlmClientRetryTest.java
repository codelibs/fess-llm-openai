/*
 * Copyright 2012-2025 CodeLibs Project and the Others.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 */
package org.codelibs.fess.llm.openai;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import org.codelibs.fess.llm.LlmException;
import org.codelibs.fess.llm.LlmStreamCallback;
import org.codelibs.fess.openai.util.OpenAiRetry;
import org.codelibs.fess.unit.UnitFessTestCase;
import org.junit.jupiter.api.Test;

public class OpenAiLlmClientRetryTest extends UnitFessTestCase {

    /**
     * Verifies that {@link OpenAiLlmClient#executeWithRetry} invokes
     * {@link LlmStreamCallback#onRetry} once between every pair of attempts (i.e. n-1
     * times for n attempts) and supplies the expected operation label, attempt
     * counters, and a non-null cause.
     */
    @Test
    public void test_executeWithRetry_invokesOnRetryBetweenAttempts() throws Exception {
        final OpenAiLlmClient client = new OpenAiLlmClient() {
            @Override
            protected int getRetryMaxAttempts() {
                return 3;
            }

            @Override
            protected long getRetryBaseDelayMs() {
                return 0L; // skip real backoff sleep
            }
        };

        final AtomicInteger retryCount = new AtomicInteger(0);
        final List<Integer> seenAttempts = new ArrayList<>();
        final List<Throwable> seenCauses = new ArrayList<>();
        final LlmStreamCallback cb = new LlmStreamCallback() {
            @Override
            public void onChunk(final String chunk, final boolean done) {
                // not used in this test
            }

            @Override
            public void onRetry(final String op, final int attempt, final int max, final long sleepMs, final Throwable cause) {
                retryCount.incrementAndGet();
                seenAttempts.add(attempt);
                seenCauses.add(cause);
                assertEquals("test", op);
                assertEquals(3, max);
                assertTrue("sleepMs should be >= 0", sleepMs >= 0);
                assertNotNull(cause);
            }
        };

        final AtomicInteger attempts = new AtomicInteger(0);
        try {
            client.executeWithRetry("test", () -> {
                attempts.incrementAndGet();
                throw new OpenAiRetry.RetryableHttpException(500, "boom", -1L);
            }, cb);
            fail("expected LlmException after retries are exhausted");
        } catch (final LlmException expected) {
            assertTrue("message should mention retryable error: " + expected.getMessage(), expected.getMessage().contains("retryable"));
        }

        assertEquals("HTTP call should run exactly maxAttempts times", 3, attempts.get());
        assertEquals("onRetry fires between attempts (n-1 times)", 2, retryCount.get());
        assertEquals(List.of(1, 2), seenAttempts);
        for (final Throwable cause : seenCauses) {
            assertTrue("cause should be RetryableHttpException, got: " + cause, cause instanceof OpenAiRetry.RetryableHttpException);
        }
    }

    /**
     * Verifies that the 2-arg overload of {@code executeWithRetry} (used by the
     * non-streaming {@code chat()} path) still works when no callback is supplied.
     */
    @Test
    public void test_executeWithRetry_nullCallback_doesNotThrow() throws Exception {
        final OpenAiLlmClient client = new OpenAiLlmClient() {
            @Override
            protected int getRetryMaxAttempts() {
                return 2;
            }

            @Override
            protected long getRetryBaseDelayMs() {
                return 0L;
            }
        };

        final AtomicInteger attempts = new AtomicInteger(0);
        try {
            client.executeWithRetry("chat", () -> {
                attempts.incrementAndGet();
                throw new OpenAiRetry.RetryableHttpException(503, "unavailable", -1L);
            });
            fail("expected LlmException after retries are exhausted");
        } catch (final LlmException expected) {
            // ok
        }
        assertEquals(2, attempts.get());
    }

    /**
     * The exponential term {@code base * 2^(attempt-1)} grows without bound; each sleep must be
     * clamped to {@code getRetryMaxDelayMs()} so a throttled endpoint cannot hold an interactive
     * chat request for the whole {@code (retry.max - 1)} doubling series. The sleep is observed
     * through {@link LlmStreamCallback#onRetry}, which receives the exact interval about to be
     * slept.
     */
    @Test
    public void test_executeWithRetry_capsExponentialBackoffAtMaxDelay() throws Exception {
        // base=3000ms, attempt 1 => 3000ms +/- 600ms jitter: always far above the 50ms cap, so the
        // clamp is deterministic.
        final List<Long> sleeps = runOneRetry(3000L, 50L, -1L);
        assertEquals(List.of(50L), sleeps);
    }

    /**
     * A server-provided {@code Retry-After} overrides the exponential backoff but must not escape
     * the per-sleep cap: with a persistently throttling endpoint it would otherwise be honored for
     * every retry.
     */
    @Test
    public void test_executeWithRetry_capsHonoredRetryAfterAtMaxDelay() throws Exception {
        // Retry-After: 3s = 3000ms (no jitter on this path), capped to the 50ms ceiling.
        final List<Long> sleeps = runOneRetry(0L, 50L, 3L);
        assertEquals(List.of(50L), sleeps);
    }

    /**
     * Runs a call that fails once with a retryable status and then succeeds, and returns the
     * sleep intervals reported to the retry callback.
     *
     * @param baseDelayMs the exponential base delay.
     * @param maxDelayMs the per-sleep cap.
     * @param retryAfterSeconds the {@code Retry-After} hint carried by the failure, or {@code -1}.
     * @return the reported sleep intervals in milliseconds.
     */
    private List<Long> runOneRetry(final long baseDelayMs, final long maxDelayMs, final long retryAfterSeconds) throws Exception {
        final OpenAiLlmClient client = new OpenAiLlmClient() {
            @Override
            protected int getRetryMaxAttempts() {
                return 2;
            }

            @Override
            protected long getRetryBaseDelayMs() {
                return baseDelayMs;
            }

            @Override
            protected long getRetryMaxDelayMs() {
                return maxDelayMs;
            }
        };
        final List<Long> sleeps = new ArrayList<>();
        final LlmStreamCallback cb = new LlmStreamCallback() {
            @Override
            public void onChunk(final String chunk, final boolean done) {
                // not used in this test
            }

            @Override
            public void onRetry(final String op, final int attempt, final int max, final long sleepMs, final Throwable cause) {
                sleeps.add(sleepMs);
            }
        };
        final AtomicInteger attempts = new AtomicInteger(0);
        final String result = client.executeWithRetry("test", () -> {
            if (attempts.incrementAndGet() == 1) {
                throw new OpenAiRetry.RetryableHttpException(429, "slow down", retryAfterSeconds);
            }
            return "ok";
        }, cb);
        assertEquals("ok", result);
        return sleeps;
    }
}
