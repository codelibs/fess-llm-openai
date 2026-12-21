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

import org.codelibs.fess.unit.UnitFessTestCase;
import org.junit.jupiter.api.Test;

/**
 * Pins the real configuration read of {@code rag.llm.openai.retry.max.delay.ms}: the default, a
 * configured value, and the fallback for a value that would disable the cap.
 *
 * <p>{@link #isUseOneTimeContainer()} is true because a value read through the real FessConfig is
 * memoized for the lifetime of the container; a planted value would otherwise leak into the next
 * test, order-dependently.
 */
public class OpenAiLlmClientRetryConfigTest extends UnitFessTestCase {

    private static final String KEY = "fess.config.rag.llm.openai.retry.max.delay.ms";

    @Override
    protected boolean isUseOneTimeContainer() {
        return true;
    }

    @Test
    public void test_getRetryMaxDelayMs_default() {
        assertEquals(60000L, new OpenAiLlmClient().getRetryMaxDelayMs());
    }

    @Test
    public void test_getRetryMaxDelayMs_readsConfiguredValue() {
        assertEquals(98765L, readWith("98765"));
    }

    @Test
    public void test_getRetryMaxDelayMs_zeroFallsBackToDefault() {
        // A cap of 0 would clamp every sleep to nothing and silently disable backoff.
        assertEquals(60000L, readWith("0"));
    }

    @Test
    public void test_getRetryMaxDelayMs_negativeFallsBackToDefault() {
        assertEquals(60000L, readWith("-5"));
    }

    @Test
    public void test_getRetryMaxDelayMs_nonNumericFallsBackToDefault() {
        assertEquals(60000L, readWith("soon"));
    }

    private static long readWith(final String value) {
        System.setProperty(KEY, value);
        try {
            return new OpenAiLlmClient().getRetryMaxDelayMs();
        } finally {
            System.clearProperty(KEY);
        }
    }
}
