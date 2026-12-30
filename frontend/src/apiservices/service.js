import { env } from '@/util/constants/common';

const FETCH_TIMEOUT_MS = 10000;

export const getDataServiceMidCashe = async (url) => {
    try {
        const response = await fetch(`${env.API_BASE_URL}${url}`, {
            method: 'POST',
            headers: {
                Accept: "application/json",
                "Content-Type": "application/json",
                'X-SECURE-KEY': `${env.ACCESS_TOKEN}`
            },
            signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
            next: { revalidate: 3600}
        });

        const responseObj = await response.json();

        return responseObj;

    } catch (err) {
        return { data: null };
    }
};
export const getDataServiceLongCashe = async (url) => {
    try {
        const response = await fetch(`${env.API_BASE_URL}${url}`, {
            method: 'POST',
            headers: {
                Accept: "application/json",
                "Content-Type": "application/json",
                'X-SECURE-KEY': `${env.ACCESS_TOKEN}`
            },
            signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
            next: { revalidate: 7200 }
        });

        const responseObj = await response.json();

        return responseObj;

    } catch (err) {
        return { data: null };
    }
};
export const getDataService = async (url) => {
    try {
        const response = await fetch(`${env.API_BASE_URL}${url}`, {
            method: 'POST',
            headers: {
                Accept: "application/json",
                "Content-Type": "application/json",
                'X-SECURE-KEY': `${env.ACCESS_TOKEN}`
            },
            signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
            next: { revalidate: 120 }
        });

        const responseObj = await response.json();

        return responseObj;

    } catch (err) {
        return { data: null };
    }
};
export const postService = async (url, slug) => {

    try {
        const response = await fetch(`${env.API_BASE_URL}${url}`, {
            method: 'post',
            headers: {
                Accept: "application/json",
                "Content-Type": "application/json",
                'X-SECURE-KEY': `${env.ACCESS_TOKEN}`
            },
            body: JSON.stringify({ slug: slug }),
            signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
            next: { revalidate: 120 }
        });

        const responseObj = await response.json();
        return responseObj;
    } catch (err) {
        return { data: null };
    }

}
export const postServiceLongCashe = async (url, slug) => {

    try {
        const response = await fetch(`${env.API_BASE_URL}${url}`, {
            method: 'post',
            headers: {
                Accept: "application/json",
                "Content-Type": "application/json",
                'X-SECURE-KEY': `${env.ACCESS_TOKEN}`
            },
            body: JSON.stringify({ slug: slug }),
            signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
            next: { revalidate: 7200 }
        });

        const responseObj = await response.json();
        return responseObj;
    } catch (err) {
        return { data: null };
    }

}
export const postServiceData = async (url, accessToken, payload) => {
    try {
        const response = await fetch(`${env.API_BASE_URL}${url}`, {
            method: 'post',
            headers: {
                Accept: "application/json",
                "Content-Type": "application/json",
                'X-SECURE-KEY': accessToken
            },
            body: JSON.stringify({ slug: payload }),
            signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
            next: { revalidate: 120 }
        });

        const responseObj = await response.json();
        return responseObj;
    } catch (err) {
        return { data: null };
    }

}
