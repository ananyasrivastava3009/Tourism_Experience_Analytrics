create database tourism_analytics;
USE tourism_analytics;
USE tourism_analytics;

SELECT COUNT(*)
FROM tourism_data;

SELECT *
FROM tourism_data
LIMIT 10;
USE tourism_analytics;

DROP TABLE IF EXISTS tourism_data;
select count(*)
SELECT COUNT(*) AS Total_Records
FROM final_tourism_data;

SELECT Country, COUNT(*) AS Tourist_Count
FROM final_tourism_data
GROUP BY Country
ORDER BY Tourist_Count DESC;

SELECT Continent, COUNT(*) AS Tourist_Count
FROM final_tourism_data
GROUP BY Continent
ORDER BY Tourist_Count DESC;

SELECT Attraction, COUNT(*) AS Visit_Count
FROM final_tourism_data
GROUP BY Attraction
ORDER BY Visit_Count DESC
LIMIT 10;

SELECT Attraction, ROUND(AVG(Rating), 2) AS Average_Rating,
COUNT(*) AS Total_Reviews
FROM final_tourism_data
GROUP BY Attraction
ORDER BY Average_Rating DESC
LIMIT 10;

SELECT VisitModeName, COUNT(*) AS Tourist_Count
FROM final_tourism_data
GROUP BY VisitModeName
ORDER BY Tourist_Count DESC;

SELECT AttractionType, COUNT(*) AS Visit_Count
FROM final_tourism_data
GROUP BY AttractionType
ORDER BY Visit_Count DESC;

SELECT VisitYear, COUNT(*) AS Tourist_Count
FROM final_tourism_data
GROUP BY VisitYear
ORDER BY VisitYear;

SELECT VisitMonth, COUNT(*) AS Tourist_Count
FROM final_tourism_data
GROUP BY VisitMonth
ORDER BY VisitMonth;

SELECT COUNT(*) AS total_records
FROM final_tourism_data;
